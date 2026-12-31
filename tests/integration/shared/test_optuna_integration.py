from collections.abc import Callable
from dataclasses import replace
from typing import Any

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
