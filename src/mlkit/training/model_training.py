"""Fit and evaluate configured model pipelines."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import effective_n_jobs
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from threadpoolctl import threadpool_limits

from mlkit.classification.calibration import (
    fit_calibrated_classifier,
    reliability_diagram,
)
from mlkit.classification.probabilities import validate_and_align_probabilities
from mlkit.classification.threshold import select_f1_threshold
from mlkit.common.timing import Timer
from mlkit.config.schemas import TrainingConfig
from mlkit.evaluation.feature_importance import (
    FeatureImportance,
    permutation_feature_importance,
)
from mlkit.evaluation.metrics import evaluate_model
from mlkit.models import (
    MODEL_CATALOG,
    build_model_pipeline,
    create_model,
)
from mlkit.training.cross_validation import make_cv_splits
from mlkit.training.early_stopping import (
    EarlyStoppingPipeline,
    stopping_metadata,
    with_early_stopping,
)
from mlkit.training.features import (
    FeatureSelection,
    aggregate_fold_importances,
    build_selected_pipeline,
    select_feature_columns,
    select_influential_features,
)
from mlkit.use_cases import UseCase


def fit_estimator(
    estimator: BaseEstimator,
    train_df: pd.DataFrame,
    *,
    use_case: UseCase,
    method: str = "none",
    n_splits: int = 4,
    n_jobs: int = 1,
    random_state: int = 42,
) -> BaseEstimator:
    """Fit a model and optionally calibrate classification probabilities.

    Args:
        estimator: Unfitted estimator or pipeline.
        train_df: Training DataFrame, including target, features and potentially
            any other columns used for CV.
        use_case: Task, target, feature and cross-validation contract.
        method: Calibration method. One of ``none``, ``sigmoid`` or ``isotonic``.
        n_splits: Number of calibration folds.
        n_jobs: Job budget for calibration.
        random_state: Seed for random CV folds.

    Returns:
        The fitted estimator, calibrated if method is not 'none'.

    Raises:
        ValueError: If the target, features, calibration method or folds are invalid.
    """
    if use_case.target_column not in train_df.columns:
        raise ValueError(
            f"Training target column '{use_case.target_column}' is missing."
        )
    X_train = select_feature_columns(
        df=train_df, feature_columns=use_case.feature_columns, data_name="Training"
    )
    y_train = train_df[use_case.target_column]
    fit_params = (
        {"split_metadata": stopping_metadata(use_case, data=train_df)}
        if isinstance(estimator, EarlyStoppingPipeline)
        else {}
    )
    if use_case.task == "regression":
        if method != "none":
            raise ValueError("Probability calibration is not supported for regression.")
        return estimator.fit(X_train, y_train, **fit_params)
    if method == "none":
        if not hasattr(estimator, "predict_proba"):
            raise ValueError(
                f"Classifier '{estimator.__class__.__name__}' does not expose "
                "predict_proba; set calibration_method to 'sigmoid' or 'isotonic'."
            )
        return estimator.fit(X_train, y_train, **fit_params)
    if method not in {"sigmoid", "isotonic"}:
        raise ValueError(
            "Calibration method must be one of 'none', 'sigmoid', or 'isotonic'."
        )
    splits = make_cv_splits(
        use_case=use_case, df=train_df, n_splits=n_splits, random_state=random_state
    )
    return fit_calibrated_classifier(
        estimator=estimator,
        features=X_train,
        targets=y_train,
        method=method,
        cv=splits,
        n_jobs=n_jobs,
        fit_params=fit_params,
    )


@dataclass
class TrainingResult:
    """Fitted estimator and reproducible evaluation outputs from training."""

    trained_pipeline: BaseEstimator
    metrics: dict[str, float]
    model_config: dict[str, Any]
    feature_names_in: list[str]
    feature_names_out: list[str]
    threshold: float | None
    threshold_data: str
    calibration_figure: Figure | None
    feature_selection: FeatureSelection | None = None
    fold_importances: list[FeatureImportance] | None = None
    excluded_features: tuple[str, ...] = ()
    early_stopping: dict[str, Any] | None = None


def train_model(
    use_case: UseCase,
    config: TrainingConfig,
    fit_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_params_override: Mapping[str, Any] | None = None,
    calibration_method: str = "none",
    n_jobs: int = 1,
) -> TrainingResult:
    """Fit and evaluate a configured model pipeline.

    Args:
        use_case: Explicit data contract to be used for model training.
        config: Training, feature, preprocessing, model, calibration-fold,
            promotion, and registry settings.
        fit_df: Validated fitting DataFrame containing features and target.
        validation_df: Independent training holdout for threshold selection.
        test_df: Validated test DataFrame containing features and target.
        model_params_override: Optional model parameters overriding configured
            values for this fit.
        calibration_method: Probability calibration method for this fit.
        n_jobs: Total CPU job budget for tuning, fitting, or calibration folds.
    Returns:
        TrainingResult containing the fitted pipeline, evaluation metrics,
        effective model configuration and feature names. Depending on use case
        and task, threshold selection details, calibration figure, feature
        importances and excluded features can also be included.

    Raises:
        ValueError: If required model features are missing or the
            model or targets are invalid.
    """
    if not isinstance(calibration_method, str) or calibration_method not in {
        "none",
        "sigmoid",
        "isotonic",
    }:
        raise ValueError(
            "Calibration method must be one of 'none', 'sigmoid', or 'isotonic'."
        )
    if type(n_jobs) is not int or n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs must be a positive integer or -1.")
    if model_params_override is not None and "random_state" in model_params_override:
        raise ValueError("Use the model seed override instead of random_state.")
    if use_case.task == "regression" and calibration_method != "none":
        raise ValueError("Probability calibration is not supported for regression.")
    logger = logging.getLogger(__name__)
    target_column = use_case.target_column

    try:
        X_train = select_feature_columns(
            df=fit_df,
            feature_columns=use_case.feature_columns,
            data_name="Training",
        )
        y_train = fit_df[target_column]
        X_validation = select_feature_columns(
            df=validation_df,
            feature_columns=use_case.feature_columns,
            data_name="Validation",
        )
        y_validation = validation_df[target_column]
        X_test = select_feature_columns(
            df=test_df,
            feature_columns=use_case.feature_columns,
            data_name="Test",
        )
        y_test = test_df[target_column]
        if use_case.task == "classification" and set(y_train) != set(
            use_case.class_labels
        ):
            raise ValueError("Training data must contain all target classes.")
        logger.info(
            "Prepared training data: %d rows and %d features; test "
            "data: %d rows and %d features (target '%s').",
            len(X_train),
            X_train.shape[1],
            len(X_test),
            X_test.shape[1],
            target_column,
        )

        model, model_config = create_model(
            task=use_case.task,
            model_alias=config.model.model_alias,
            model_params=(config.model.model_params | (model_params_override or {})),
            n_jobs=(n_jobs if calibration_method == "none" else 1),
            random_state=config.model_seed,
        )
        logger.info(
            "Using model '%s' with params %s.",
            config.model.model_alias,
            model_config,
        )

        model_pipeline = build_model_pipeline(
            model=model,
            feature_builder=use_case.build_feature_builder(),
            num_impute_strategy=config.preprocessing.numeric_impute_strategy,
            cat_impute_strategy=config.preprocessing.categorical_impute_strategy,
            target_transform=config.target_transform,
        )
        if config.model.model_alias == "lgbm" and config.model.early_stopping.enabled:
            model_pipeline = with_early_stopping(
                pipeline=model_pipeline,
                use_case=use_case,
                config=config.model.early_stopping,
                random_state=config.training_seed,
            )
        feature_selection = None
        fold_importances = None
        excluded_features: tuple[str, ...] = ()
        thread_limit = (
            1
            if calibration_method != "none"
            or MODEL_CATALOG[config.model.model_alias][use_case.task].get(
                "supports_n_jobs", False
            )
            else effective_n_jobs(n_jobs)
        )
        if config.feature_selection.enabled:
            if X_validation.empty or (
                use_case.task == "classification"
                and set(y_validation) != set(use_case.class_labels)
            ):
                raise ValueError(
                    "Feature selection requires a nonempty validation cohort "
                    "containing every target class."
                )
            logger.info("Fitting preliminary model for validation feature selection.")
            with threadpool_limits(limits=thread_limit):
                preliminary = fit_estimator(
                    estimator=model_pipeline,
                    train_df=fit_df,
                    use_case=use_case,
                    method=calibration_method,
                    n_splits=config.calibration.n_splits,
                    n_jobs=n_jobs,
                    random_state=config.training_seed,
                )
            fold_importances = permutation_feature_importance(
                model=preliminary,
                X=X_validation,
                y=y_validation,
                n_repeats=config.feature_selection.n_repeats,
                random_state=config.training_seed,
                n_jobs=n_jobs,
            )
            aggregate_importance, excluded_features = aggregate_fold_importances(
                importances=fold_importances
            )
            feature_selection = select_influential_features(
                importance=aggregate_importance,
                threshold=config.feature_selection.threshold,
            )
            model_pipeline = build_selected_pipeline(
                pipeline=model_pipeline,
                selection=feature_selection,
            )
            logger.info(
                "Selected %d transformed features; %d were dropped and %d "
                "were not shared by every fold.",
                len(feature_selection.selected),
                len(feature_selection.dropped),
                len(excluded_features),
            )
        logger.info(
            "Starting fit for model '%s' with calibration method '%s'.",
            config.model.model_alias,
            calibration_method,
        )

        with threadpool_limits(limits=thread_limit), Timer() as fit_timer:
            trained_model = fit_estimator(
                estimator=model_pipeline,
                train_df=fit_df,
                use_case=use_case,
                method=calibration_method,
                n_splits=config.calibration.n_splits,
                n_jobs=n_jobs,
                random_state=config.training_seed,
            )
        logger.info("Model pipeline fit completed in %.3f seconds.", fit_timer.duration)

        multiclass = use_case.class_selection_strategy == "argmax"
        if multiclass or use_case.task == "regression":
            threshold = None
            threshold_data = "N/A"
        else:
            logger.info(
                "Selecting decision threshold with strategy '%s' on training validation.",
                use_case.class_selection_strategy,
            )
            y_proba_validation = trained_model.predict_proba(X_validation)[:, 1]
            threshold = select_f1_threshold(
                y_true=y_validation, y_prob=y_proba_validation
            )
            threshold_data = "validation split"
            logger.info("Selected decision threshold %f.", threshold)

        fitted_base_pipeline = (
            trained_model.calibrated_classifiers_[0].estimator
            if isinstance(trained_model, CalibratedClassifierCV)
            else trained_model
        )
        stopping_info = None
        if config.model.model_alias == "lgbm":
            stopping_info = {"enabled": config.model.early_stopping.enabled}
            if config.model.early_stopping.enabled:
                stopping_pipelines = (
                    [fold.estimator for fold in trained_model.calibrated_classifiers_]
                    if isinstance(trained_model, CalibratedClassifierCV)
                    else [trained_model]
                )
                stopping_info["fits"] = [
                    pipeline.early_stopping_info_ for pipeline in stopping_pipelines
                ]
        feature_names_out = (
            fitted_base_pipeline.named_steps["preprocessor"]
            .get_feature_names_out()
            .tolist()
        )
        logger.info(
            "With %d input features resulting in a total of %d transformed features.",
            len(X_train.columns),
            len(feature_names_out),
        )

        with Timer() as pred_timer:
            if use_case.task == "regression":
                predictions = np.asarray(trained_model.predict(X_test), dtype=float)
            else:
                probabilities = trained_model.predict_proba(X_test)
                predictions = (
                    validate_and_align_probabilities(
                        probabilities=probabilities,
                        model_classes=trained_model.classes_,
                        target_classes=use_case.class_labels,
                    )
                    if multiclass
                    else probabilities[:, 1]
                )
        logger.info(
            "Prediction on test set completed in %.3f seconds.", pred_timer.duration
        )

        logger.info("Evaluating model on test data.")
        metrics = evaluate_model(
            y_true=y_test,
            predictions=predictions,
            task=use_case.task,
            classes=use_case.class_labels if multiclass else None,
            threshold=threshold,
            calibration_bins=config.calibration.n_bins,
            fit_time_sec=fit_timer.duration,
            pred_time_sec=pred_timer.duration,
        )
        logger.info("Evaluation metrics: %s", vars(metrics))
        calibration_figure = (
            reliability_diagram(
                y_test,
                predictions,
                n_bins=config.calibration.n_bins,
                classes=use_case.class_labels if multiclass else None,
            )
            if use_case.task == "classification"
            else None
        )
        if calibration_figure is not None:
            logger.info(
                "Prepared calibration reliability diagram with %d bins.",
                config.calibration.n_bins,
            )
        return TrainingResult(
            trained_pipeline=trained_model,
            metrics=vars(metrics),
            model_config=model_config,
            feature_names_in=list(X_train.columns),
            feature_names_out=feature_names_out,
            threshold=threshold,
            threshold_data=threshold_data,
            calibration_figure=calibration_figure,
            feature_selection=feature_selection,
            fold_importances=fold_importances,
            excluded_features=excluded_features,
            early_stopping=stopping_info,
        )
    except Exception:
        logger.exception(
            "Training failed for target column '%s' and model '%s'.",
            target_column,
            config.model.model_alias,
        )
        raise
