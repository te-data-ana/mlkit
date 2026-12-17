"""Focused tests for forecasting validation, evaluation and persistence."""

import numpy as np
import pandas as pd
import pytest

from mlkit.config.forecasting import ForecastFeatures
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
        frequency="D",
    )
    history_df["time"] = pd.to_datetime(history_df["time"].dt.date) + pd.to_timedelta(
        history_df.groupby("zone").cumcount(), unit="D"
    )
    result = train_forecast(
        use_case=case,
        df=history_df,
        model_alias="linreg",
        min_history=7,
        features=ForecastFeatures(lags=[1, 7], date_features=["dayofweek"]),
    )
    test = result.predictions.query("split == 'test'")
    scales = {}
    for series, group in history_df.loc[history_df["time"] <= result.cutoff].groupby(
        "zone"
    ):
        targets = group.sort_values("time")["target"].to_numpy(dtype=float)
        scales[series] = np.mean(
            np.abs(targets[case.horizon :] - targets[: -case.horizon])
        )
    expected_mase = np.mean(
        np.abs(test["prediction"] - test["target"]) / test["zone"].map(scales)
    )
    assert result.metrics["test_prediction_mase"] == pytest.approx(
        expected_mase, abs=5e-6
    )
    assert result.metrics["test_prediction_mean_error"] == pytest.approx(
        (test["prediction"] - test["target"]).mean(), abs=5e-6
    )
    assert "test_baseline_mase" in result.metrics
    assert "prediction_mase" in result.window_metrics[0]
    assert "_mase_scale" not in result.predictions
    assert test["time"].max() == (result.cutoff + pd.Timedelta(days=6))


@pytest.mark.integration
def test_rolling_predictions_do_not_use_future_targets(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    kwargs = {
        "model_alias": "linreg",
        "num_validation_windows": 3,
        "min_history": 12,
        "features": forecast_features,
    }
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
        min_history=12,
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
            min_history=12,
            series_ids=original.series_ids,
        )


@pytest.mark.integration
def test_training_with_date_features_and_no_lags(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=1,
        features=ForecastFeatures(date_features=["hour"]),
    )
    assert len(result.predictions.query("split == 'test'")) == 18


@pytest.mark.integration
def test_constant_series_has_undefined_mase(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    history_df["target"] = 1.0
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        features=forecast_features,
    )

    assert result.metrics["test_prediction_mase"] is None
    assert result.metrics["test_baseline_mase"] is None
    assert all(window["prediction_mase"] is None for window in result.window_metrics)
    assert all(window["baseline_mase"] is None for window in result.window_metrics)


@pytest.mark.integration
def test_training_with_lag_transforms_and_no_raw_lags(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    features = ForecastFeatures.model_validate(
        {
            "lag_transforms": {
                "RollingMean": [{"lags": [1], "params": {"window_size": 4}}]
            }
        }
    )
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=4,
        features=features,
    )
    assert len(result.predictions.query("split == 'test'")) == 18


@pytest.mark.integration
def test_differenced_target_accepts_declared_minimum_history(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    min_history = 14
    features = ForecastFeatures.model_validate(
        {
            "lags": [1, 6, 12],
            "date_features": ["hour"],
            "target_transforms": [
                {"name": "Differences", "params": {"differences": [2]}}
            ],
        }
    )
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=min_history,
        features=features,
    )
    history = history_df.loc[history_df["time"] <= result.cutoff]
    minimum = history.groupby("zone").tail(min_history)
    forecast = predict_forecast(
        model=result.model,
        use_case=forecast_case,
        history_df=minimum,
        min_history=min_history,
        series_ids=result.series_ids,
    )
    assert len(forecast) == 18
    assert np.isfinite(forecast["prediction"]).all()
