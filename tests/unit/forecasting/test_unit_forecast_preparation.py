"""Test forecasting data preparation."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from mlkit.forecasting import preparation
from tests.support.forecasting import (
    forecast_preparation_encoded_spec as _encoded_spec,
)
from tests.support.forecasting import (
    forecast_preparation_spec as _spec,
)


def test_feature_target_source_rejects_ambiguous_mappings() -> None:
    with pytest.raises(ValueError, match="Target source"):
        replace(_spec(), target_source="ids")
    with pytest.raises(ValueError, match="must differ"):
        replace(_spec(), target_source="features", target_series={"time": "a"})
    with pytest.raises(ValueError, match="must differ"):
        replace(_spec(), target_source="features", target_series={"temp": "a"})


def test_categorical_spec_rejects_collisions_and_leakage() -> None:
    spec = _encoded_spec()
    with pytest.raises(ValueError, match="output names"):
        replace(spec, categorical_features={"category": {"a": "temperature"}})
    with pytest.raises(ValueError, match="distinct dynamic sources"):
        replace(spec, target_feature_columns=("missing",))
    with pytest.raises(ValueError, match="must differ"):
        replace(spec, dynamic_features={"volume": "temperature"})


def test_spec_discovery_rejects_missing_duplicate_and_wrong_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _spec()
    point = SimpleNamespace(name="sample", load=lambda: spec)
    monkeypatch.setattr(preparation, "entry_points", lambda *, group: [point])
    assert preparation.get_uci_forecasting_preparation("sample") == spec
    with pytest.raises(ValueError, match="Expected one"):
        preparation.get_uci_forecasting_preparation("unknown")
    monkeypatch.setattr(preparation, "entry_points", lambda *, group: [point, point])
    with pytest.raises(ValueError, match="Expected one"):
        preparation.get_uci_forecasting_preparation("sample")
    point.load = lambda: replace(spec, use_case="other")
    monkeypatch.setattr(preparation, "entry_points", lambda *, group: [point])
    with pytest.raises(ValueError, match="Invalid"):
        preparation.get_uci_forecasting_preparation("sample")
