"""Test forecasting preparation pipeline behavior."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from mlkit.forecasting.preparation_pipeline import (
    _audit,
    prepare_forecast_frame,
)
from tests.support.forecasting import (
    forecast_preparation_case as _case,
)
from tests.support.forecasting import (
    forecast_preparation_spec as _spec,
)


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
def test_target_gap_audit_reports_missing_target_windows(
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


def _write_snapshot(
    snapshot_dir: Path,
    *,
    rows: int = 4,
    duplicate: bool = False,
) -> None:
    snapshot_dir.mkdir()
    times = pd.date_range("2020-01-01", periods=rows, freq="h")
    features = pd.DataFrame(
        {
            "time": [value.strftime("%Y-%m-%d %H:%M") for value in times],
            "temp": [10.0 + index for index in range(rows)],
            "rain": [0.0, 1.0, 0.0, 1.0][:rows],
        }
    )
    targets = pd.DataFrame({"volume": [1, 2, 3, 4][:rows]})
    if duplicate:
        features = pd.concat([features, features.iloc[[1]]], ignore_index=True)
        targets = pd.concat([targets, targets.iloc[[1]]], ignore_index=True)
    features.to_parquet(snapshot_dir / "features.parquet", index=False)
    targets.to_parquet(snapshot_dir / "targets.parquet", index=False)


def test_prepare_forecast_frame_returns_long_frame_and_audit(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    _write_snapshot(snapshot_dir)

    frame, audit = prepare_forecast_frame(
        snapshot_dir,
        use_case=_case(),
        spec=_spec(),
        max_target_gap=1,
    )

    assert frame.columns.tolist() == ["station", "time", "count", "temperature", "rain"]
    assert frame["station"].unique().tolist() == ["station_a"]
    assert frame["time"].is_monotonic_increasing
    assert audit["source_rows"] == 4
    assert audit["before"]["rows"] == 4
    assert audit["after"]["rows"] == 4
    assert audit["removed_rows"] == 0


def test_prepare_forecast_frame_aggregates_duplicates(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    _write_snapshot(snapshot_dir, duplicate=True)

    frame, audit = prepare_forecast_frame(snapshot_dir, use_case=_case(), spec=_spec())

    assert len(frame) == 4
    assert audit["removed_rows"] == 1
    assert frame["temperature"].tolist() == [10.0, 11.0, 12.0, 13.0]


def test_write_forecast_snapshot_replaces_destination_and_writes_audit(
    tmp_path: Path,
) -> None:
    from mlkit.config import RuntimeSettings
    from mlkit.forecasting.preparation_pipeline import write_forecast_snapshot

    settings = RuntimeSettings(project_root=tmp_path)
    destination = settings.data_dir / "prepared"
    destination.mkdir(parents=True)
    old = pd.DataFrame({"old": [1]})
    old.to_parquet(destination / "data.parquet")

    frame = pd.DataFrame(
        {
            "station": ["station_a", "station_a"],
            "time": pd.to_datetime(
                ["2020-01-01", "2020-01-01 01:00"],
                format="mixed",
            ),
            "count": [1, 2],
            "temperature": [10.0, 11.0],
            "rain": [0.0, 1.0],
        }
    )
    write_forecast_snapshot(
        df=frame,
        audit={"before": {}, "after": {}},
        dataset_name="prepared",
        use_case=_case(),
        settings=settings,
    )

    assert not (destination / "old").exists()
    assert not (destination / "data.parquet").exists()
    result = pd.read_parquet(destination)
    assert result["count"].tolist() == [1, 2]
    assert "old" not in result
    assert (settings.data_dir / "prepared.audit.json").exists()
