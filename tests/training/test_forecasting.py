"""Focused tests for forecasting validation, evaluation and persistence."""

import numpy as np
import pandas as pd
import pytest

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
        frequency="D",
        horizon=6,
        lags=(1, 7),
        date_features=("dayofweek",),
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
        min_history=12,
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
            min_history=12,
        )
