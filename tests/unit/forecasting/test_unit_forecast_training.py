"""Test forecasting model training."""

from dataclasses import replace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from mlkit.config.forecasting import ForecastFeatures
from mlkit.config.tuning import TuningConfig
from mlkit.forecasting.training import predict_forecast, train_forecast
from mlkit.use_cases import ForecastingUseCase
from tests.support.forecasting import (
    ForecastingTemperatureFeatures as TemperatureFeatures,
)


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


def test_train_forecast_returns_evaluation_and_final_fit(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTimeseries:
        lag_transforms: ClassVar[dict] = {}
        target_transforms: ClassVar[dict] = {}

    class FakeModel:
        ts = FakeTimeseries()

        def __init__(self) -> None:
            self.fitted = False

        def cross_validation(self, df, **kwargs):
            del kwargs
            times = pd.DatetimeIndex(df["time"].drop_duplicates().sort_values())
            start = len(times) - 6
            origin = times[start - 1]
            rows = []
            for zone in sorted(df["zone"].unique()):
                for time in times[start : start + 6]:
                    rows.append(
                        {
                            "zone": zone,
                            "cutoff": origin,
                            "time": time,
                            "target": float(
                                df.loc[df["time"] == time, "target"].iloc[0]
                            ),
                            "forecast": 1.0,
                        }
                    )
            return pd.DataFrame(rows)

        def fit(self, **kwargs):
            del kwargs
            self.fitted = True

    fake = FakeModel()
    monkeypatch.setattr(
        "mlkit.forecasting.training.create_forecast_model",
        lambda *args, **kwargs: (fake, {"model_alias": "linreg"}),
    )

    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
        num_validation_windows=1,
    )

    assert fake.fitted
    assert result.cutoff == history_df["time"].max()
    assert result.series_ids == ("a", "b", "c")
    assert len(result.predictions) == 18
    assert set(result.metrics) == {
        "val_prediction_mae",
        "val_prediction_rmse",
        "val_prediction_mean_error",
        "val_prediction_mase",
        "val_baseline_mae",
        "val_baseline_rmse",
        "val_baseline_mean_error",
        "val_baseline_mase",
    }


def test_predict_forecast_returns_valid_horizon(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    class FakeTimeseries:
        lag_transforms: ClassVar[dict] = {}
        target_transforms: ClassVar[dict] = {}

    class FakeModel:
        ts = FakeTimeseries()

        def predict(self, h, new_df, X_df):
            del h, new_df, X_df
            cutoff = pd.Timestamp("2020-01-01 16:30")
            rows = []
            for zone in ("a", "b", "c"):
                for offset in range(6):
                    rows.append(
                        {
                            "zone": zone,
                            "time": cutoff + pd.Timedelta(minutes=10 * (offset + 1)),
                            "forecast": 1.25,
                        }
                    )
            return pd.DataFrame(rows)

    result = predict_forecast(
        model=FakeModel(),
        use_case=forecast_case,
        features=ForecastFeatures(lags=[1]),
        history_df=history_df,
        min_history=12,
        series_ids=("a", "b", "c"),
        fitted_cutoff=history_df["time"].max(),
    )

    assert len(result) == 18
    assert result["prediction"].tolist() == [1.25] * 18
