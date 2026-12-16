"""Tests for forecast contracts and discovery."""

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from mlkit.use_cases import ForecastingUseCase, registry


@pytest.mark.unit
def test_history_validation_rejects_gaps_and_unexpected_features(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="gap"):
        forecast_case.validate(history_df.drop(index=5))
    with pytest.raises(ValueError, match="exactly"):
        forecast_case.validate(history_df.assign(weather=1))
    with pytest.raises(ValueError, match="duplicate"):
        forecast_case.validate(pd.concat([history_df, history_df.iloc[[0]]]))
    with pytest.raises(ValueError, match="timezone-naive"):
        forecast_case.validate(
            history_df.assign(time=history_df["time"].dt.tz_localize("UTC"))
        )
    with pytest.raises(ValueError, match="finite"):
        forecast_case.validate(history_df.assign(target=float("inf")))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("frequency", "horizon"),
    [("invalid", 6), ("10min", 0), ("10min", True), ("-10min", 6)],
)
def test_invalid_forecast_contract(frequency: str, horizon: int) -> None:
    with pytest.raises(ValueError):
        ForecastingUseCase(
            name="sample",
            description=None,
            series_column="zone",
            time_column="time",
            target_column="target",
            horizon=horizon,
            min_history=12,
            mlforecast_params={
                "freq": frequency,
                "lags": [1, 6, 12],
                "date_features": ["hour"],
            },
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("params", "min_history"),
    [
        ({"freq": "10min", "models": "unexpected"}, 12),
        ({"lags": [1]}, 12),
        ({"freq": "10min", "lags": [0]}, 12),
        ({"freq": "10min", "lags": [True]}, 12),
        ({"freq": "10min", "lags": "12"}, 12),
        ({"freq": "10min", "date_features": [1]}, 12),
        ({"freq": "10min", "lag_transforms": {0: []}}, 12),
        ({"freq": "10min", "lag_transforms": {13: []}}, 12),
        ({"freq": "10min", "lags": [13]}, 12),
        ({"freq": "10min"}, True),
    ],
)
def test_invalid_forecast_parameters(
    forecast_case: ForecastingUseCase, params: dict, min_history: int
) -> None:
    with pytest.raises(ValueError):
        replace(forecast_case, mlforecast_params=params, min_history=min_history)


@pytest.mark.unit
def test_forecast_registry_discovers_independently(
    monkeypatch: pytest.MonkeyPatch, forecast_case: ForecastingUseCase
) -> None:
    calls = []

    def entry_points(*, group: str) -> list[SimpleNamespace]:
        calls.append(group)
        return [SimpleNamespace(load=lambda: forecast_case)]

    monkeypatch.setattr(registry, "_FORECAST_CASES", {})
    monkeypatch.setattr(registry, "_FORECAST_DISCOVERED", False)
    monkeypatch.setattr(registry, "entry_points", entry_points)
    assert registry.get_forecasting_use_case("sample") is forecast_case
    assert registry.get_forecasting_use_case("sample") is forecast_case
    assert calls == ["mlkit.forecasting_use_cases"]
    with pytest.raises(ValueError, match="already registered"):
        registry.register_forecasting_use_case(forecast_case)
    with pytest.raises(ValueError, match="Unknown forecasting"):
        registry.get_forecasting_use_case("missing")
