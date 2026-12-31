"""Focused tests for forecasting validation, evaluation and persistence."""

import subprocess
import sys
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from utilsforecast.feature_engineering import fourier

from mlkit.config.forecasting import ForecastFeatures, FourierSpec
from mlkit.config.tuning import TuningConfig
from mlkit.forecasting import tuning as forecast_tuning
from mlkit.forecasting.config import ForecastEarlyStoppingConfig
from mlkit.forecasting.features import add_fourier_features
from mlkit.forecasting.model import create_forecast_model
from mlkit.forecasting.training import train_forecast
from mlkit.use_cases import ForecastingUseCase
from tests.support.integration_cases import (
    ForecastingTemperatureFeatures as TemperatureFeatures,
)


@pytest.mark.unit
def test_forecast_training_import_does_not_load_tabular_workflow() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import mlkit.forecasting.training\n"
                "assert 'mlkit.training' not in sys.modules\n"
                "assert 'mlkit.evaluation' not in sys.modules\n"
            ),
        ],
        check=True,
    )


@pytest.mark.unit
def test_fourier_values_are_stable_across_windows_and_series(
    forecast_case: ForecastingUseCase,
) -> None:
    features = ForecastFeatures(fourier=[FourierSpec(season_length=12, k=2)])
    times = pd.date_range("1969-12-31 23:30", periods=20, freq="10min")
    frame = pd.concat(
        [pd.DataFrame({"zone": zone, "time": times}) for zone in ("a", "b")],
        ignore_index=True,
    )
    reference, _ = fourier(
        pd.DataFrame({"unique_id": "ref", "ds": np.arange(12)}),
        freq=1,
        season_length=12,
        k=2,
    )
    generated = add_fourier_features(
        df=frame, use_case=forecast_case, features=features
    )
    columns = list(features.fourier_feature_columns)
    steps = (
        times.astype("datetime64[ns]").astype("int64") // pd.Timedelta("10min").value
    )
    expected = reference[columns].to_numpy()[steps % 12]
    np.testing.assert_array_equal(
        generated.loc[generated.zone == "a", columns], expected
    )
    np.testing.assert_array_equal(
        generated.loc[generated.zone == "b", columns], expected
    )
    subset = frame.groupby("zone", sort=False).tail(8)
    pd.testing.assert_frame_equal(
        add_fourier_features(df=subset, use_case=forecast_case, features=features),
        generated.loc[subset.index],
    )
    earlier = frame.loc[frame.time < times[12]]
    later = frame.loc[frame.time >= times[12]]
    pd.testing.assert_frame_equal(
        pd.concat(
            [
                add_fourier_features(
                    df=earlier, use_case=forecast_case, features=features
                ),
                add_fourier_features(
                    df=later, use_case=forecast_case, features=features
                ),
            ]
        ).sort_index(),
        generated,
    )
    with pytest.raises(ValueError, match="collide"):
        add_fourier_features(df=generated, use_case=forecast_case, features=features)


@pytest.mark.unit
def test_fourier_and_generated_forecast_names_must_not_collide(
    forecast_case: ForecastingUseCase,
) -> None:
    with pytest.raises(ValueError, match="collide"):
        create_forecast_model(
            use_case=forecast_case,
            model_alias="linreg",
            features=ForecastFeatures(
                date_features=["sin1_12"],
                fourier=[FourierSpec(season_length=12, k=1)],
            ),
        )


@pytest.mark.unit
@pytest.mark.parametrize("tuning_enabled", [False, True])
@pytest.mark.parametrize("offset", [10, -20, -1])
@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("target", "contain no nulls"),
        ("temperature", "contain no nulls"),
        ("gap", "timestamp gap|common series timestamp grid"),
    ],
)
def test_training_rejects_missing_history(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    tuning_enabled: bool,
    offset: int,
    problem: str,
    message: str,
) -> None:
    history = history_df.assign(temperature=280.0)
    index = history.index[offset]
    if problem == "gap":
        history = history.drop(index)
    else:
        history.loc[index, problem] = np.nan
    with pytest.raises(ValueError, match=message):
        train_forecast(
            use_case=replace(forecast_case, dynamic_features=TemperatureFeatures),
            df=history,
            model_alias="linreg",
            min_history=2,
            season_length=6,
            features=ForecastFeatures(lags=[1]),
            tuning=TuningConfig(
                enabled=tuning_enabled, n_trials=1, n_splits=2, metric="mae"
            ),
        )


@pytest.mark.unit
def test_forecast_stopping_requires_pre_evaluation_history(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    times = history_df["time"].drop_duplicates().sort_values()
    short_history = history_df.loc[history_df["time"].isin(times.iloc[:20])]

    with pytest.raises(ValueError, match="early-stopping windows"):
        train_forecast(
            use_case=forecast_case,
            df=short_history,
            model_alias="lgbm",
            model_params={"n_estimators": 2, "verbosity": -1},
            min_history=2,
            season_length=6,
            features=ForecastFeatures(lags=[1]),
            num_validation_windows=1,
            step_size=6,
        )


@pytest.mark.unit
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

    monkeypatch.setattr(forecast_tuning, "LightGBMCV", FakeCV)
    monkeypatch.setattr(forecast_tuning, "_setup_lightgbm_cv", setup)
    result = forecast_tuning.tune_forecast(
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


@pytest.mark.unit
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
        forecast_tuning.tune_forecast(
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


@pytest.mark.unit
@pytest.mark.parametrize("n_jobs", [0, -2, True])
def test_train_forecast_rejects_invalid_job_budgets(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    n_jobs: int,
) -> None:
    with pytest.raises(ValueError, match="n_jobs"):
        train_forecast(
            use_case=forecast_case,
            df=history_df,
            model_alias="linreg",
            min_history=12,
            season_length=6,
            features=forecast_features,
            n_jobs=n_jobs,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "options",
    [
        {"random_state": True},
        {"training_random_state": -1},
        {"model_random_state": 2**32},
        {"model_params": {"random_state": 7}},
    ],
)
def test_train_forecast_rejects_invalid_seeds(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    options: dict,
) -> None:
    with pytest.raises(ValueError):
        train_forecast(
            use_case=forecast_case,
            df=history_df,
            model_alias="ridge",
            min_history=12,
            season_length=6,
            features=forecast_features,
            **options,
        )
