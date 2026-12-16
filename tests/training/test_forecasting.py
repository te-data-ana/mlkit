"""Focused tests for forecasting validation, evaluation and persistence."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import Differences

from mlkit.training.forecasting import predict_forecast, train_forecast
from mlkit.use_cases import ForecastingUseCase


@pytest.mark.integration
def test_daily_frequency_forecasting(history_df: pd.DataFrame) -> None:
    case = ForecastingUseCase(
        name="daily",
        description=None,
        series_column="zone",
        time_column="time",
        target_column="target",
        horizon=6,
        min_history=7,
        mlforecast_params={"freq": "D", "lags": [1, 7], "date_features": ["dayofweek"]},
    )
    history_df["time"] = pd.to_datetime(history_df["time"].dt.date) + pd.to_timedelta(
        history_df.groupby("zone").cumcount(), unit="D"
    )
    result = train_forecast(use_case=case, df=history_df, model_alias="linreg")
    assert result.predictions.query("split == 'test'")["time"].max() == (
        result.cutoff + pd.Timedelta(days=6)
    )


@pytest.mark.integration
def test_rolling_predictions_do_not_use_future_targets(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    kwargs = {"model_alias": "linreg", "num_validation_windows": 3}
    original = train_forecast(forecast_case, history_df, **kwargs)
    first_origin = original.predictions["origin"].min()
    modified = history_df.copy()
    modified.loc[modified["time"] > first_origin, "target"] += 5000
    changed = train_forecast(forecast_case, modified, **kwargs)
    left = original.predictions.query("origin == @first_origin")
    right = changed.predictions.query("origin == @first_origin")
    np.testing.assert_allclose(left["prediction"], right["prediction"])
    np.testing.assert_allclose(left["baseline"], right["baseline"])
    assert len(original.predictions.query("split == 'test'")) == 18
    test_history_df = history_df.loc[history_df["time"] <= original.cutoff]
    forecast = predict_forecast(
        model=original.model,
        use_case=forecast_case,
        history_df=test_history_df,
        series_ids=original.series_ids,
    )
    assert len(forecast) == 18
    assert forecast["time"].min() == original.cutoff + pd.Timedelta("10min")
    assert forecast["time"].max() == original.cutoff + pd.Timedelta("60min")
    with pytest.raises(ValueError, match="fitted series"):
        predict_forecast(
            model=original.model,
            use_case=forecast_case,
            history_df=test_history_df.query("zone != 'c'"),
            series_ids=original.series_ids,
        )


@pytest.mark.integration
def test_training_with_date_features_and_no_lags(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    case = replace(
        forecast_case,
        min_history=1,
        mlforecast_params={"freq": "10min", "date_features": ["hour"]},
    )
    result = train_forecast(use_case=case, df=history_df, model_alias="linreg")
    assert len(result.predictions.query("split == 'test'")) == 18


@pytest.mark.integration
def test_training_with_lag_transforms_and_no_raw_lags(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    case = replace(
        forecast_case,
        min_history=4,
        mlforecast_params={
            "freq": "10min",
            "lag_transforms": {1: [RollingMean(window_size=4)]},
        },
    )
    result = train_forecast(use_case=case, df=history_df, model_alias="linreg")
    assert len(result.predictions.query("split == 'test'")) == 18


@pytest.mark.integration
def test_differenced_target_accepts_declared_minimum_history(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    case = replace(
        forecast_case,
        min_history=14,
        mlforecast_params={
            **forecast_case.mlforecast_params,
            "target_transforms": [Differences([2])],
        },
    )
    result = train_forecast(use_case=case, df=history_df, model_alias="linreg")
    history = history_df.loc[history_df["time"] <= result.cutoff]
    minimum = history.groupby("zone").tail(case.min_history)
    forecast = predict_forecast(
        model=result.model,
        use_case=case,
        history_df=minimum,
        series_ids=result.series_ids,
    )
    assert len(forecast) == 18
    assert np.isfinite(forecast["prediction"]).all()
