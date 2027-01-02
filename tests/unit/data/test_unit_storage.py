"""Test data storage behavior."""

from pathlib import Path

import pandas as pd
import pytest

from mlkit.config import RuntimeSettings
from mlkit.data.storage import (
    _partition_filters,
    read_parquet_dataset,
    write_parquet_dataset,
)


def test_partition_filters_include_every_month_in_range() -> None:
    assert _partition_filters(
        pd.Timestamp("2025-12-15"),
        pd.Timestamp("2026-02-01"),
    ) == [
        [("year", "==", 2025), ("month", "==", 12)],
        [("year", "==", 2026), ("month", "==", 1)],
        [("year", "==", 2026), ("month", "==", 2)],
    ]


def test_partition_filters_reject_reversed_dates() -> None:
    with pytest.raises(ValueError, match="before or equal"):
        _partition_filters(pd.Timestamp("2026-02-01"), pd.Timestamp("2026-01-01"))


def test_write_and_read_unpartitioned_parquet_round_trip(tmp_path: Path) -> None:
    settings = RuntimeSettings(project_root=tmp_path)
    frame = pd.DataFrame({"id": [1, 2], "value": [1.5, 2.5]})

    write_parquet_dataset(df=frame, dataset_name="features", settings=settings)

    pd.testing.assert_frame_equal(
        read_parquet_dataset(dataset_name="features", settings=settings),
        frame,
    )


def test_write_and_read_partitioned_parquet_with_date_bounds(tmp_path: Path) -> None:
    settings = RuntimeSettings(project_root=tmp_path)
    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(["2025-12-31", "2026-01-15", "2026-02-01"]),
            "value": [1, 2, 3],
        }
    )
    write_parquet_dataset(
        df=frame,
        dataset_name="history",
        timestamp_column="time",
        settings=settings,
    )

    result = read_parquet_dataset(
        dataset_name="history",
        timestamp_column="time",
        start="2026-01-01",
        end="2026-01-31",
        settings=settings,
    )

    pd.testing.assert_frame_equal(
        result.drop(columns=["year", "month"]),
        pd.DataFrame({"time": pd.to_datetime(["2026-01-15"]), "value": [2]}),
    )


def test_partition_overwrite_removes_only_matching_months(tmp_path: Path) -> None:
    settings = RuntimeSettings(project_root=tmp_path)
    original = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-01-01", "2026-02-01"]),
            "value": [10, 20],
        }
    )
    write_parquet_dataset(
        df=original,
        dataset_name="history",
        timestamp_column="time",
        settings=settings,
    )

    replacement = pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-01-10", "2026-03-10"]),
            "value": [11, 30],
        }
    )
    write_parquet_dataset(
        df=replacement,
        dataset_name="history",
        timestamp_column="time",
        overwrite_partitions=True,
        settings=settings,
    )

    result = read_parquet_dataset(
        dataset_name="history",
        timestamp_column="time",
        settings=settings,
    )
    assert result["value"].tolist() == [11, 20, 30]


def test_storage_rejects_layout_conflicts_and_invalid_bounds(tmp_path: Path) -> None:
    settings = RuntimeSettings(project_root=tmp_path)
    write_parquet_dataset(
        df=pd.DataFrame({"time": pd.to_datetime(["2026-01-01"]), "value": [1]}),
        dataset_name="mixed",
        timestamp_column="time",
        settings=settings,
    )
    with pytest.raises(ValueError, match="incompatible layout"):
        write_parquet_dataset(
            df=pd.DataFrame({"value": [2]}),
            dataset_name="mixed",
            settings=settings,
        )

    with pytest.raises(ValueError, match="both be provided"):
        read_parquet_dataset(
            dataset_name="mixed",
            timestamp_column="time",
            start="2026-01-01",
            settings=settings,
        )
    with pytest.raises(ValueError, match="timestamp column"):
        read_parquet_dataset(
            dataset_name="mixed",
            start="2026-01-01",
            end="2026-01-31",
            settings=settings,
        )
