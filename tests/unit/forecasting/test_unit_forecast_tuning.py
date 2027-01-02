"""Test forecasting model tuning."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlkit.config.forecasting import ForecastFeatures
from mlkit.config.tuning import TuningConfig
from mlkit.forecasting import tuning
from mlkit.forecasting.config import ForecastEarlyStoppingConfig
from mlkit.use_cases import ForecastingUseCase


@pytest.mark.parametrize(
    ("scores", "cap", "expected_rounds", "best", "expected_score"),
    [
        ([3.0, 2.0, 1.0], 7, [3, 3, 1], 7, 1.0),
        ([1.5, 1.0, 1.6], 10, [3, 3, 3], 6, 1.0),
        ([0.0], 10, [3], 3, 0.0),
    ],
)
def test_lightgbm_tuning_stopping_and_cap(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    scores: list[float],
    cap: int,
    expected_rounds: list[int],
    best: int,
    expected_score: float,
) -> None:
    increments: list[int] = []

    class FakeCV:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.ts = type("FakeTimeSeries", (), {})()

        def partial_fit(self, count: int) -> float:
            increments.append(count)
            return scores[len(increments) - 1]

    def setup(cv: Any, **kwargs: Any) -> None:
        del cv
        metric = kwargs["metric"]
        assert metric([2.0, 3.0], [-1.0, 2.0], None, None) == 1.5
        with pytest.raises(ValueError, match="invalid predictions"):
            metric([1.0], [np.nan], None, None)

    monkeypatch.setattr(tuning, "LightGBMCV", FakeCV)
    monkeypatch.setattr(tuning, "_setup_lightgbm_cv", setup)
    result = tuning.tune_forecast(
        replace(forecast_case, target_type="count"),
        history_df,
        model_alias="lgbm",
        model_params={"n_estimators": cap},
        features=ForecastFeatures(lags=[1]),
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
        early_stopping=ForecastEarlyStoppingConfig(
            eval_every=3, early_stopping_evals=2
        ),
        random_state=42,
        n_jobs=1,
        step_size=2,
        refit_every=None,
    )
    assert increments == expected_rounds
    assert result.best_params["n_estimators"] == best
    assert result.best_score == expected_score


@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 0},
        {"num_iterations": 5},
        {"num_threads": 2},
        {"seed": 3},
        {"boosting_type": "dart"},
        {"objective": lambda *_args: None},
    ],
)
def test_forecast_lightgbm_rejects_conflicting_stopping_parameters(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    params: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="LightGBM"):
        tuning.tune_forecast(
            forecast_case,
            history_df,
            model_alias="lgbm",
            model_params=params,
            features=ForecastFeatures(lags=[1]),
            tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
            random_state=42,
            n_jobs=1,
            step_size=2,
            refit_every=None,
        )
