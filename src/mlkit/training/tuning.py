"""Optuna search for model hyperparameters using configured CV."""

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from mlkit.config.schemas import TrainingConfig
from mlkit.evaluation import validate_and_align_probabilities
from mlkit.models import (
    MODEL_CATALOG,
    build_model_pipeline,
    create_model,
)
from mlkit.training.cross_validation import make_cv_splits
from mlkit.training.early_stopping import stopping_metadata, with_early_stopping
from mlkit.training.features import select_feature_columns
from mlkit.use_cases import UseCase

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TuningResult:
    """Best hyperparameters and reproducibility metadata from an Optuna study."""

    best_params: dict[str, Any]
    best_score: float
    metric: str
    n_trials: int
    n_splits: int
    time_column: str | None
    early_stopping_best_iterations: tuple[int, ...] | None = None


def _align_decision_scores(
    scores: ArrayLike,
    model_classes: ArrayLike,
    target_classes: tuple[int, ...],
) -> np.ndarray:
    """Align multiclass decision scores to the declared class order."""
    scores_array = np.asarray(scores)
    classes = np.asarray(model_classes)
    if (
        scores_array.ndim != 2
        or scores_array.shape[1] != len(classes)
        or set(classes) != set(target_classes)
    ):
        raise ValueError(
            "Multiclass decision scores must have one column per target class."
        )
    return scores_array[
        :, [int(np.flatnonzero(classes == value)[0]) for value in target_classes]
    ]


def _suggest_parameters(
    trial: optuna.Trial,
    search_space: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Sample one catalog-defined parameter set for an Optuna trial."""
    suggestions: dict[str, Any] = {}
    for name, definition in search_space.items():
        kind = definition["type"]
        if kind == "int":
            suggestions[name] = trial.suggest_int(
                name,
                definition["low"],
                definition["high"],
                step=definition.get("step", 1),
                log=definition.get("log", False),
            )
        elif kind == "float":
            suggestions[name] = trial.suggest_float(
                name,
                definition["low"],
                definition["high"],
                step=definition.get("step"),
                log=definition.get("log", False),
            )
        elif kind == "categorical":
            suggestions[name] = trial.suggest_categorical(
                name,
                definition["choices"],
            )
        else:
            raise ValueError(
                f"Unsupported search-space type '{kind}' for parameter '{name}'."
            )
    return suggestions


def optimize_hyperparameters(
    use_case: UseCase,
    config: TrainingConfig,
    train_df: pd.DataFrame,
    n_jobs: int = 1,
) -> TuningResult:
    """Optimize the configured model on the selected CV folds.

    Args:
        use_case: Use-case contract for the training data.
        config: Training configuration with tuning parameters.
        train_df: Training data, including timestamps for temporal CV.
        n_jobs: Total CPU job budget for parallel trials.
    Returns:
        Optimized catalog-defined parameters and study metadata.

    Raises:
        ValueError: If tuning settings, model search space, timestamps,
            labels, required model features, or folds are invalid.
    """
    if type(n_jobs) is not int or n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs must be a positive integer or -1.")
    tuning = config.tuning
    if tuning.n_trials < 1:
        raise ValueError("Tuning n_trials must be at least 1.")
    task_metric_options = {
        ("classification", "roc_auc"): {
            "direction": "maximize",
            "metric": roc_auc_score,
        },
        ("classification", "pr_auc"): {
            "direction": "maximize",
            "metric": average_precision_score,
        },
        ("regression", "mae"): {
            "direction": "minimize",
            "metric": mean_absolute_error,
        },
    }
    direction_metric_option = task_metric_options.get((use_case.task, tuning.metric))
    if direction_metric_option is None:
        valid_metrics = {
            metric for task, metric in task_metric_options if task == use_case.task
        }
        raise ValueError(
            f"Unsupported tuning metric '{tuning.metric}'. "
            f"Choose from {sorted(valid_metrics)}."
        )
    direction = direction_metric_option.get("direction")
    metric = direction_metric_option.get("metric")
    alias = config.model.model_alias
    if alias not in MODEL_CATALOG or use_case.task not in MODEL_CATALOG[alias]:
        raise ValueError(f"Model '{alias}' does not support task '{use_case.task}'.")
    search_space = MODEL_CATALOG[alias][use_case.task].get("search_space", {})
    if not search_space:
        raise ValueError(f"Model '{alias}' does not define an Optuna search space.")

    target_column = use_case.target_column
    time_column = use_case.time_column
    train_features = select_feature_columns(
        df=train_df,
        feature_columns=use_case.feature_columns,
        data_name="Tuning",
    )
    folds = make_cv_splits(
        use_case,
        df=train_df,
        n_splits=tuning.n_splits,
        random_state=config.training_seed,
    )

    def score_regression(
        pipeline: Pipeline, features: pd.DataFrame, targets: pd.Series
    ) -> float:
        return float(metric(targets, pipeline.predict(features)))

    def score_classification(
        pipeline: Pipeline, features: pd.DataFrame, targets: pd.Series
    ) -> float:
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(features)
            ranking_scores = (
                validate_and_align_probabilities(
                    probabilities=probabilities,
                    model_classes=pipeline.classes_,
                    target_classes=use_case.class_labels,
                )
                if len(use_case.class_labels) > 2
                else probabilities[:, 1]
            )
        elif hasattr(pipeline, "decision_function"):
            ranking_scores = pipeline.decision_function(features)
            if len(use_case.class_labels) > 2:
                if (
                    getattr(
                        pipeline.named_steps["model"], "decision_function_shape", None
                    )
                    == "ovo"
                ):
                    raise ValueError(
                        "Multiclass tuning requires one-vs-rest decision scores, not one-vs-one scores."
                    )
                ranking_scores = _align_decision_scores(
                    scores=ranking_scores,
                    model_classes=pipeline.classes_,
                    target_classes=use_case.class_labels,
                )
        else:
            raise ValueError(
                f"Classifier '{config.model.model_alias}' supports neither "
                "predict_proba nor decision_function for ranking metrics."
            )
        if len(use_case.class_labels) > 2:
            indicator = np.column_stack(
                [targets.to_numpy() == value for value in use_case.class_labels]
            )
            return float(metric(indicator, ranking_scores, average="macro"))
        return float(metric(targets, ranking_scores))

    scoring_options = {
        "classification": score_classification,
        "regression": score_regression,
    }
    score_fold = scoring_options[use_case.task]

    def objective(trial: optuna.Trial) -> float:
        trial_params = _suggest_parameters(trial, search_space)
        fold_scores: list[float] = []
        best_iterations: list[int] = []
        for train_indices, validation_indices in folds:
            model, _ = create_model(
                task=use_case.task,
                model_alias=config.model.model_alias,
                model_params=config.model.model_params | trial_params,
                n_jobs=1,
                random_state=config.model_seed,
            )
            pipeline = build_model_pipeline(
                model=model,
                feature_builder=use_case.build_feature_builder(),
                num_impute_strategy=config.preprocessing.numeric_impute_strategy,
                cat_impute_strategy=config.preprocessing.categorical_impute_strategy,
                target_transform=config.target_transform,
            )
            fold_train_features = train_features.iloc[train_indices]
            fold_validation_features = train_features.iloc[validation_indices]
            fold_train_targets = train_df.iloc[train_indices][target_column]
            fold_validation_targets = train_df.iloc[validation_indices][target_column]
            if alias == "lgbm" and config.model.early_stopping.enabled:
                pipeline = with_early_stopping(
                    pipeline=pipeline,
                    use_case=use_case,
                    config=config.model.early_stopping,
                    random_state=config.training_seed,
                )
                pipeline.fit(
                    X=fold_train_features,
                    y=fold_train_targets,
                    split_metadata=stopping_metadata(
                        use_case=use_case,
                        data=train_df.iloc[train_indices],
                    ),
                )
                best_iterations.append(pipeline.early_stopping_info_["best_iteration"])
            else:
                pipeline.fit(X=fold_train_features, y=fold_train_targets)
            fold_scores.append(
                score_fold(
                    pipeline=pipeline,
                    features=fold_validation_features,
                    targets=fold_validation_targets,
                )
            )
        if best_iterations:
            trial.set_user_attr("early_stopping_best_iterations", best_iterations)
        return float(np.mean(fold_scores))

    logger.info(
        "Starting Optuna study for model '%s': %d trials, %d %s folds, metric '%s'.",
        config.model.model_alias,
        tuning.n_trials,
        tuning.n_splits,
        use_case.split_strategy,
        tuning.metric,
    )
    study = optuna.create_study(
        direction=direction,
        sampler=optuna.samplers.TPESampler(seed=config.training_seed),
    )
    with threadpool_limits(limits=1):
        study.optimize(func=objective, n_trials=tuning.n_trials, n_jobs=n_jobs)
    best_value = round(float(study.best_value), 5)
    best_params = dict(study.best_params)
    logger.info(
        "Optuna study completed: best %s=%f with params %s.",
        tuning.metric,
        best_value,
        best_params,
    )
    return TuningResult(
        best_params=best_params,
        best_score=best_value,
        metric=tuning.metric,
        n_trials=tuning.n_trials,
        n_splits=tuning.n_splits,
        time_column=time_column,
        early_stopping_best_iterations=(
            tuple(study.best_trial.user_attrs["early_stopping_best_iterations"])
            if "early_stopping_best_iterations" in study.best_trial.user_attrs
            else None
        ),
    )
