from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from mlkit._optuna import suggest_parameters
from mlkit.config.schemas import (
    ModelConfig,
    TargetTransformConfig,
    TrainingConfig,
)
from mlkit.config.tuning import TuningConfig
from mlkit.models import MODEL_CATALOG, create_model
from mlkit.training import tuning
from mlkit.training.tuning import (
    _align_decision_scores,
    optimize_hyperparameters,
)
from mlkit.use_cases import UseCase


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_lightgbm_search_space_produces_fittable_parameters(task: str) -> None:
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=7))
    trial = study.ask()
    params = suggest_parameters(trial, MODEL_CATALOG["lgbm"][task]["search_space"])
    model, _ = create_model(
        task=task, model_alias="lgbm", model_params=params, n_jobs=1, random_state=7
    )
    X = np.arange(240, dtype=float).reshape(80, 3)
    y = np.arange(80) % 2 if task == "classification" else np.arange(80, dtype=float)

    model.fit(X, y)
    assert np.isfinite(model.predict(X)).all()


@pytest.mark.integration
def test_optimize_regression_mae(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    config = TrainingConfig(
        model=ModelConfig("rf", {"n_estimators": 3}),
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
    )
    result = optimize_hyperparameters(
        use_case=regression_use_case,
        config=config,
        train_df=regression_data_factory(24),
    )
    assert result.metric == "mae"
    assert result.best_score >= 0


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "targets", "expected"),
    [
        ("log1p", [0.0, 3.0, 0.0, 3.0], 1.5),
        ("log", [1.0, 9.0, 1.0, 9.0], 4.0),
    ],
)
def test_tuning_scores_inverse_transformed_predictions(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    targets: list[float],
    expected: float,
) -> None:
    rows = regression_data_factory(4)
    rows["target"] = targets
    monkeypatch.setattr(
        tuning,
        "make_cv_splits",
        lambda *args, **kwargs: [(np.array([0, 1]), np.array([2, 3]))] * 2,
    )
    monkeypatch.setattr(tuning, "create_model", lambda **kwargs: (DummyRegressor(), {}))
    config = TrainingConfig(
        model=ModelConfig("dt", {}),
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
        target_transform=TargetTransformConfig(name=name),
    )
    assert (
        optimize_hyperparameters(regression_use_case, config, rows).best_score
        == expected
    )


@pytest.mark.integration
def test_optimize_multiclass_pr_auc(
    multiclass_use_case: UseCase,
    multiclass_data_factory: Callable[[int], pd.DataFrame],
    config_factory: Callable[..., TrainingConfig],
) -> None:
    config = replace(
        config_factory(), tuning=TuningConfig(n_trials=1, n_splits=2, metric="pr_auc")
    )
    result = optimize_hyperparameters(
        use_case=multiclass_use_case,
        config=config,
        train_df=multiclass_data_factory(90),
    )
    assert 0 <= result.best_score <= 1


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fixture_name", "metric", "expected", "direction"),
    [
        ("binary_use_case", "roc_auc", 0.5, "maximize"),
        ("binary_use_case", "pr_auc", 0.75, "maximize"),
        ("multiclass_use_case", "roc_auc", 0.5, "maximize"),
        ("multiclass_use_case", "pr_auc", 2 / 3, "maximize"),
        ("regression_use_case", "mae", 0.75, "minimize"),
    ],
)
def test_fold_scoring_uses_mean_and_task_direction(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    fixture_name: str,
    metric: str,
    expected: float,
    direction: str,
) -> None:
    use_case: UseCase = request.getfixturevalue(fixture_name)
    multiclass = fixture_name == "multiclass_use_case"
    labels = [0, 1, 2, 0, 1, 2] if multiclass else [0, 1, 0, 1]
    frame = pd.DataFrame(
        {name: np.arange(len(labels)) for name in use_case.feature_columns}
    )
    frame[use_case.target_column] = labels
    split = 3 if multiclass else 2
    folds = [
        (np.arange(split), np.arange(split)),
        (np.arange(split), np.arange(split, 2 * split)),
    ]
    monkeypatch.setattr(tuning, "make_cv_splits", lambda *args, **kwargs: folds)

    class PipelineSpy:
        classes_ = np.array([2, 0, 1] if multiclass else [0, 1])

        def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
            return self

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.array([1.0, 3.0, 0.0, 1.0])[X.index]

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            if not multiclass:
                scores = np.array([0.1, 0.9, 0.9, 0.1])[X.index]
                return np.column_stack([1 - scores, scores])
            probabilities = np.full((len(X), 3), 0.1)
            for row, index in enumerate(X.index):
                label = labels[index]
                probabilities[row] = (
                    np.full(3, 0.1) if index < split else np.full(3, 0.475)
                )
                probabilities[row, label] = 0.8 if index < split else 0.05
            return probabilities[:, [2, 0, 1]]

    monkeypatch.setattr(tuning, "build_model_pipeline", lambda **kwargs: PipelineSpy())
    original_create_study = optuna.create_study
    directions: list[str] = []

    def create_study(**kwargs: Any) -> optuna.Study:
        directions.append(kwargs["direction"])
        return original_create_study(**kwargs)

    monkeypatch.setattr(optuna, "create_study", create_study)
    config = replace(
        config_factory(model_alias="dt"),
        tuning=TuningConfig(n_trials=1, n_splits=2, metric=metric),
    )
    result = optimize_hyperparameters(use_case, config, frame)
    assert result.best_score == pytest.approx(round(expected, 5))
    assert directions == [direction]


@pytest.mark.unit
@pytest.mark.parametrize("decision_shape", ["ovr", "ovo"])
def test_multiclass_decision_scores_are_aligned_and_ovo_rejected(
    multiclass_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    decision_shape: str,
) -> None:
    labels = [0, 1, 2, 0, 1, 2]
    frame = pd.DataFrame(
        {name: np.arange(6) for name in multiclass_use_case.feature_columns}
    )
    frame[multiclass_use_case.target_column] = labels
    folds = [
        (np.arange(3), np.arange(3)),
        (np.arange(3), np.arange(3, 6)),
    ]
    monkeypatch.setattr(tuning, "make_cv_splits", lambda *args, **kwargs: folds)

    class DecisionPipeline:
        classes_ = np.array([2, 0, 1])

        def __init__(self) -> None:
            self.named_steps = {
                "model": SimpleNamespace(decision_function_shape=decision_shape)
            }

        def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
            return self

        def decision_function(self, X: pd.DataFrame) -> np.ndarray:
            return np.eye(3)[np.array(labels)[X.index]][:, [2, 0, 1]]

    monkeypatch.setattr(
        tuning, "build_model_pipeline", lambda **kwargs: DecisionPipeline()
    )
    config = replace(
        config_factory(model_alias="dt"),
        tuning=TuningConfig(n_trials=1, n_splits=2, metric="roc_auc"),
    )
    if decision_shape == "ovo":
        with pytest.raises(ValueError, match="one-vs-one"):
            optimize_hyperparameters(multiclass_use_case, config, frame)
    else:
        result = optimize_hyperparameters(multiclass_use_case, config, frame)
        assert result.best_score == 1.0


@pytest.mark.unit
def test_tuning_rejects_metric_for_wrong_task(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
    config_factory: Callable[..., TrainingConfig],
) -> None:
    config = replace(
        config_factory(model_alias="dt"),
        tuning=TuningConfig(n_trials=1, n_splits=2, metric="roc_auc"),
    )
    with pytest.raises(ValueError, match="Unsupported tuning metric"):
        optimize_hyperparameters(
            regression_use_case, config, regression_data_factory(8)
        )


@pytest.mark.unit
def test_tuning_rejects_classifier_without_ranking_output(
    binary_use_case: UseCase,
    temporal_sample_training_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    class NoRankingPipeline:
        def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
            return self

    monkeypatch.setattr(
        tuning, "build_model_pipeline", lambda **kwargs: NoRankingPipeline()
    )
    config = replace(
        config_factory(model_alias="dt"),
        tuning=TuningConfig(n_trials=1, n_splits=2, metric="roc_auc"),
    )
    with pytest.raises(ValueError, match="neither predict_proba nor decision_function"):
        optimize_hyperparameters(binary_use_case, config, temporal_sample_training_df)


@pytest.mark.unit
def test_align_decision_scores_reorders_classes() -> None:
    scores = _align_decision_scores(
        scores=[[2.0, -1.0, 0.5]],
        model_classes=[2, 0, 1],
        target_classes=(0, 1, 2),
    )
    np.testing.assert_array_equal(scores, [[-1.0, 0.5, 2.0]])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("scores", "model_classes"),
    [
        ([0.1, 0.2, 0.3], [0, 1, 2]),
        ([[0.1, 0.2]], [0, 1, 2]),
        ([[0.1, 0.2, 0.3]], [0, 1, 3]),
    ],
)
def test_align_decision_scores_rejects_mismatched_classes(
    scores: list[float] | list[list[float]], model_classes: list[int]
) -> None:
    with pytest.raises(ValueError, match="one column per target class"):
        _align_decision_scores(scores, model_classes, (0, 1, 2))


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_alias",
    [alias for alias in MODEL_CATALOG if alias not in {"dummy", "linreg"}],
)
def test_catalog_search_space_suggestions_build_each_model(
    model_alias: str,
) -> None:
    for task in ["classification", "regression"]:
        if task not in MODEL_CATALOG[model_alias]:
            continue
        if "search_space" not in MODEL_CATALOG[model_alias][task]:
            continue
        search_space = MODEL_CATALOG[model_alias][task]["search_space"]
        trial = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=7),
        ).ask()
        suggested = suggest_parameters(
            trial=trial,
            search_space=search_space,
        )
        model, _ = create_model(
            task=task,
            model_alias=model_alias,
            model_params=suggested,
        )
        assert model is not None
        assert set(suggested) == set(search_space)


@pytest.mark.integration
def test_optimize_hyperparameters_returns_study_result_and_limits_parallel_jobs(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
) -> None:
    config: TrainingConfig = config_factory(model_alias="dt")
    config = replace(
        config,
        random_state=13,
        tuning=TuningConfig(
            n_trials=2,
            n_splits=2,
            metric="roc_auc",
        ),
    )
    study_optimize = optuna.study.Study.optimize
    observed_outer_jobs: list[int] = []
    observed_estimator_jobs: list[int] = []

    def optimize_spy(
        study: optuna.study.Study,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        observed_outer_jobs.append(kwargs["n_jobs"])
        return study_optimize(study, *args, **kwargs)

    create_model = tuning.create_model

    def create_model_spy(**kwargs: Any) -> Any:
        observed_estimator_jobs.append(kwargs["n_jobs"])
        return create_model(**kwargs)

    monkeypatch.setattr(optuna.study.Study, "optimize", optimize_spy)
    monkeypatch.setattr(tuning, "create_model", create_model_spy)
    train_df = temporal_sample_training_df.copy()

    result = optimize_hyperparameters(
        config=config,
        train_df=train_df,
        use_case=binary_use_case,
        n_jobs=2,
    )

    assert set(result.best_params) == {
        "max_depth",
        "min_samples_leaf",
    }
    assert 0.0 <= result.best_score <= 1.0
    assert result.n_trials == 2
    assert result.n_splits == 2
    assert result.time_column == "reference_date"
    assert observed_outer_jobs == [2]
    assert observed_estimator_jobs
    assert set(observed_estimator_jobs) == {1}


@pytest.mark.unit
def test_optimize_hyperparameters_uses_declared_feature_columns(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
) -> None:
    config = config_factory(model_alias="dt")
    config = replace(
        config,
        random_state=13,
        tuning=TuningConfig(
            n_trials=1,
            n_splits=2,
            metric="roc_auc",
        ),
    )
    train_df = temporal_sample_training_df.copy()
    train_df["customer_id"] = range(len(train_df))
    observed_columns: list[list[str]] = []

    class PipelineSpy:
        def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
            observed_columns.append(list(X.columns))
            return self

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            return np.tile([0.5, 0.5], (len(X), 1))

    def build_pipeline(**_: object) -> PipelineSpy:
        return PipelineSpy()

    monkeypatch.setattr(tuning, "build_model_pipeline", build_pipeline)

    optimize_hyperparameters(
        config=config,
        train_df=train_df,
        use_case=binary_use_case,
    )

    assert observed_columns
    assert all(
        columns == list(binary_use_case.feature_columns) for columns in observed_columns
    )


@pytest.mark.unit
def test_optimize_hyperparameters_uses_decision_function_for_svm(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
) -> None:
    config = config_factory(model_alias="lsvm")
    config = replace(
        config,
        random_state=13,
        tuning=TuningConfig(
            n_trials=1,
            n_splits=2,
            metric="roc_auc",
        ),
    )
    train_df = temporal_sample_training_df.copy()
    decision_scores: list[np.ndarray] = []

    class DecisionFunctionPipeline:
        def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
            return self

        def decision_function(self, X: pd.DataFrame) -> np.ndarray:
            scores = np.arange(len(X), dtype=float)
            decision_scores.append(scores)
            return scores

    monkeypatch.setattr(
        tuning,
        "build_model_pipeline",
        lambda **_: DecisionFunctionPipeline(),
    )

    result = optimize_hyperparameters(
        config=config,
        train_df=train_df,
        use_case=binary_use_case,
    )

    assert result.n_trials == 1
    assert decision_scores


@pytest.mark.unit
def test_optimize_hyperparameters_rejects_classifier_without_search_space(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    sample_training_df: pd.DataFrame,
) -> None:
    config: TrainingConfig = config_factory(model_alias="dummy")
    config = replace(config, tuning=TuningConfig())

    with pytest.raises(ValueError, match="does not define an Optuna search space"):
        optimize_hyperparameters(
            config=config,
            train_df=sample_training_df,
            use_case=binary_use_case,
        )
