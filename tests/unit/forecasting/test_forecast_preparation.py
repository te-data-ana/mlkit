"""Tests for configurable UCI forecasting preparation."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from mlkit.forecasting import preparation as forecast_preparation
from mlkit.forecasting.preparation_pipeline import (
    _audit,
    prepare_forecast_frame,
)
from tests.support.integration_cases import (
    forecast_preparation_case as _case,
)
from tests.support.integration_cases import (
    forecast_preparation_encoded_spec as _encoded_spec,
)
from tests.support.integration_cases import (
    forecast_preparation_spec as _spec,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("max_target_gap", [0, -1, True, 1.5, "2"])
def test_imputation_rejects_invalid_limit(
    tmp_path: Path, max_target_gap: object
) -> None:
    with pytest.raises(ValidationError, match="max_target_gap"):
        prepare_forecast_frame(
            tmp_path, _case(), _spec(), max_target_gap=max_target_gap
        )


@pytest.mark.parametrize(
    ("offsets", "values", "expected"),
    [
        ([0, 10, 20], [1, 2, 3], []),
        ([0, 30], [1, 2], []),
        (
            [0, 10, 30, 40, 50, 70],
            [None, None, None, 4, None, 7],
            [
                {
                    "start": "2020-01-01T00:00:00",
                    "end": "2020-01-01T00:30:00",
                    "length": 4,
                }
            ],
        ),
        (
            [0, 20],
            [None, None],
            [
                {
                    "start": "2020-01-01T00:00:00",
                    "end": "2020-01-01T00:20:00",
                    "length": 3,
                }
            ],
        ),
        ([0, 10], [1, None], []),
        ([0, 5, 20], [1, None, 2], []),
        ([5, 15], [None, None], []),
    ],
)
def test_target_gap_windows(
    offsets: list[int],
    values: list[int | None],
    expected: list[dict[str, str | int]],
) -> None:
    case = replace(_case(), frequency="10min", dynamic_features=None)
    frame = pd.DataFrame(
        {
            "station": "station_a",
            "time": pd.Timestamp("2020-01-01") + pd.to_timedelta(offsets, unit="min"),
            "count": values,
        }
    )
    audit = _audit(frame, case, pd.Timestamp("1970-01-01"))
    assert audit["series"]["station_a"]["target_gaps"] == expected


def test_target_gap_summary_threshold_and_totals() -> None:
    case = replace(_case(), frequency="10min", dynamic_features=None)
    offsets = [0, 2, 5, 9, 14, 16, 21]
    frame = pd.DataFrame(
        {
            "station": "station_a",
            "time": pd.Timestamp("2020-01-01")
            + pd.to_timedelta([offset * 10 for offset in offsets], unit="min"),
            "count": 1,
        }
    )
    series = _audit(frame, case, pd.Timestamp("1970-01-01"))["series"]["station_a"]
    assert series["target_gap_summary"] == {
        "horizon": 2,
        "short": {"count": 3, "total_steps": 4, "max_length": 2},
        "long": {"count": 3, "total_steps": 11, "max_length": 4},
    }
    assert series["target_gaps"] == [
        {"start": "2020-01-01T01:00:00", "end": "2020-01-01T01:20:00", "length": 3},
        {"start": "2020-01-01T01:40:00", "end": "2020-01-01T02:10:00", "length": 4},
        {"start": "2020-01-01T02:50:00", "end": "2020-01-01T03:20:00", "length": 4},
    ]


@pytest.mark.parametrize(
    ("offsets", "long_count", "long_steps"),
    [([0, 10, 20], 0, 0), ([0, 40], 1, 3), ([5, 15], 0, 0)],
)
def test_target_gap_summary_empty_categories(
    offsets: list[int], long_count: int, long_steps: int
) -> None:
    case = replace(_case(), frequency="10min", dynamic_features=None)
    frame = pd.DataFrame(
        {
            "station": "station_a",
            "time": pd.Timestamp("2020-01-01") + pd.to_timedelta(offsets, unit="min"),
            "count": 1,
        }
    )
    series = _audit(frame, case, pd.Timestamp("1970-01-01"))["series"]["station_a"]
    assert series["target_gap_summary"] == {
        "horizon": 2,
        "short": {"count": 0, "total_steps": 0, "max_length": 0},
        "long": {
            "count": long_count,
            "total_steps": long_steps,
            "max_length": long_steps,
        },
    }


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
    monkeypatch.setattr(forecast_preparation, "entry_points", lambda *, group: [point])
    assert forecast_preparation.get_uci_forecasting_preparation("sample") == spec
    with pytest.raises(ValueError, match="Expected one"):
        forecast_preparation.get_uci_forecasting_preparation("unknown")
    monkeypatch.setattr(
        forecast_preparation, "entry_points", lambda *, group: [point, point]
    )
    with pytest.raises(ValueError, match="Expected one"):
        forecast_preparation.get_uci_forecasting_preparation("sample")
    point.load = lambda: replace(spec, use_case="other")
    monkeypatch.setattr(forecast_preparation, "entry_points", lambda *, group: [point])
    with pytest.raises(ValueError, match="Invalid"):
        forecast_preparation.get_uci_forecasting_preparation("sample")
