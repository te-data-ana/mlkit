"""Test use-case registry behavior."""

from types import SimpleNamespace

import pytest

from mlkit.use_cases import (
    ForecastingUseCase,
    UseCase,
    registry,
)
from mlkit.use_cases.registry import get_use_case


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


def test_synthetic_registry_discovers_use_cases(
    synthetic_use_case_registry: None,
    binary_use_case: UseCase,
    multiclass_use_case: UseCase,
) -> None:
    assert get_use_case(binary_use_case.name) is binary_use_case
    assert get_use_case(multiclass_use_case.name) is multiclass_use_case
    with pytest.raises(ValueError, match="Unknown use case"):
        get_use_case("missing")
