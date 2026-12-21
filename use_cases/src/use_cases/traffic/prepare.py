"""Prepare the UCI traffic snapshot for hourly forecasting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlkit.config.settings import RuntimeSettings
from mlkit.data.storage import write_parquet_dataset
from mlkit.data.uci import fetch_uci_snapshot
from mlkit.use_cases import ForecastingUseCase
from use_cases.traffic import TRAFFIC_USE_CASE


def prepare_traffic(
    snapshot_dir: Path,
    dataset_name: str,
    future_path: Path,
    cutoff: str,
    *,
    use_case: ForecastingUseCase,
    settings: RuntimeSettings | None = None,
) -> None:
    """Prepare hourly traffic history and oracle weather without filling gaps.

    Args:
        snapshot_dir: Directory with raw snapshot.
        dataset_name: Name for output dataset.
        future_path: Path to save future covariates.
        cutoff: Last observed timestamp.
        use_case: Traffic forecasting contract.
        settings: Runtime settings.

    Raises:
        ValueError: If data is invalid.
    """
    features = pd.read_parquet(snapshot_dir / "features.parquet")
    targets = pd.read_parquet(snapshot_dir / "targets.parquet")
    if features.empty or len(features) != len(targets):
        raise ValueError("Traffic features and targets must be nonempty and aligned.")
    feature_columns = list(use_case.dynamic_feature_columns)
    if set(feature_columns) != {"temp", "clouds_all"}:
        raise ValueError("Traffic forecasting requires temperature and cloud cover.")
    required = ["date_time", *feature_columns]
    if not set(required).issubset(features.columns) or list(targets.columns) != [
        "traffic_volume"
    ]:
        raise ValueError("Unexpected traffic snapshot columns.")
    frame = pd.concat(
        [features[required].reset_index(drop=True), targets.reset_index(drop=True)],
        axis=1,
    )
    frame["date_time"] = pd.to_datetime(
        frame["date_time"], format="%Y-%m-%d %H:%M:%S", errors="raise"
    )
    if frame["date_time"].isna().any() or not frame["date_time"].dt.floor("h").equals(
        frame["date_time"]
    ):
        raise ValueError("Traffic timestamps must be valid and hourly aligned.")
    for column in ("traffic_volume", "temp", "clouds_all"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column].dropna()).all():
            raise ValueError(f"Traffic column {column!r} must be finite.")
    traffic = frame.traffic_volume.dropna()
    if (traffic.lt(0) | traffic.mod(1).ne(0)).any():
        raise ValueError("Traffic counts must be non-negative integers.")
    use_case.validate_dynamic_features(frame[feature_columns], allow_missing=True)
    counts = frame.groupby("date_time").traffic_volume.nunique()
    if counts.gt(1).any():
        raise ValueError("Duplicate traffic timestamps have conflicting counts.")
    grouped = frame.groupby("date_time", sort=True).agg(
        traffic_volume=("traffic_volume", "first"),
        temp=("temp", "mean"),
        clouds_all=("clouds_all", "mean"),
    )
    missing = (
        frame.set_index("date_time")[["traffic_volume", "temp", "clouds_all"]]
        .isna()
        .groupby(level=0)
        .any()
    )
    grouped = grouped.mask(missing)
    cutoff_time = pd.Timestamp(cutoff)
    if (
        pd.isna(cutoff_time)
        or cutoff_time.tz is not None
        or cutoff_time != cutoff_time.floor("h")
    ):
        raise ValueError("Traffic cutoff must be timezone-naive and hourly aligned.")
    end = cutoff_time + pd.Timedelta(hours=use_case.horizon)
    result = grouped.reset_index()
    result.insert(0, "station", "i94_westbound_301")
    future = result.loc[
        result.date_time.gt(cutoff_time) & result.date_time.le(end),
        ["station", "date_time", *feature_columns],
    ]
    use_case.validate_future(
        future, series_ids=("i94_westbound_301",), cutoff=cutoff_time
    )
    settings = settings or RuntimeSettings()
    write_parquet_dataset(
        result,
        dataset_name,
        timestamp_column="date_time",
        overwrite_partitions=True,
        settings=settings,
    )
    future_path.parent.mkdir(parents=True, exist_ok=True)
    future.to_parquet(future_path, index=False)
    audit = {
        "source_rows": len(frame),
        "unique_hours": len(grouped),
        "duplicate_rows": len(frame) - len(grouped),
        "out_of_order_rows": int(frame.date_time.diff().lt(pd.Timedelta(0)).sum()),
        "start": grouped.index.min().isoformat(),
        "end": grouped.index.max().isoformat(),
        "future_weather": "observed oracle proxy",
    }
    audit_path = settings.data_dir / f"{dataset_name}.audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Fetch UCI traffic data and prepare the demonstration snapshot."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", type=int, required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--future", type=Path, required=True)
    parser.add_argument("--cutoff", required=True)
    args = parser.parse_args()
    fetch_uci_snapshot(args.dataset_id, args.snapshot_dir)
    prepare_traffic(
        args.snapshot_dir,
        args.dataset_name,
        args.future,
        args.cutoff,
        use_case=TRAFFIC_USE_CASE,
    )


if __name__ == "__main__":
    main()
