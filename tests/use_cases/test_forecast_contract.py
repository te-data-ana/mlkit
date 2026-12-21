"""Tests for forecast contracts and discovery."""

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from mlkit.use_cases import ForecastingUseCase, registry
from mlkit.use_cases.forecasting import ForecastTargetType


@pytest.mark.unit
@pytest.mark.parametrize(
    ("target_type", "value", "valid"),
    [
        ("continuous", -1.5, True),
        ("continuous", 0.0, True),
        ("nonnegative_continuous", -1.0, False),
        ("nonnegative_continuous", 0.5, True),
        ("count", -1, False),
        ("count", 0, True),
        ("count", 1.0, True),
        ("count", 1.5, False),
    ],
)
def test_target_type_validates_observed_values(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    target_type: ForecastTargetType,
    value: float,
    valid: bool,
) -> None:
    case = replace(forecast_case, target_type=target_type)
    history = history_df.assign(target=value)
    if valid:
        assert case.validate(history)["target"].eq(value).all()
    else:
        with pytest.raises(ValueError):
            case.validate(history)


@pytest.mark.unit
@pytest.mark.parametrize("target_type", ["invalid", "", None, 1, True])
def test_invalid_target_type(
    forecast_case: ForecastingUseCase, target_type: object
) -> None:
    with pytest.raises((TypeError, ValueError), match="target"):
        replace(forecast_case, target_type=target_type)


@pytest.mark.unit
@pytest.mark.parametrize(
    "target_type", ["continuous", "nonnegative_continuous", "count"]
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_target_types_reject_nonfinite_history(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    target_type: ForecastTargetType,
    value: float,
) -> None:
    with pytest.raises(ValueError):
        replace(forecast_case, target_type=target_type).validate(
            history_df.assign(target=value)
        )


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
            frequency=frequency,
            horizon=horizon,
        )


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
