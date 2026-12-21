"""Prepare the UCI traffic snapshot for hourly forecasting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlkit.config.settings import RuntimeSettings
from mlkit.data.storage import write_parquet_dataset
from mlkit.data.uci import fetch_uci_snapshot
from use_cases.traffic import TRAFFIC_USE_CASE


def prepare_traffic(
    snapshot_dir: Path,
    dataset_name: str,
    observations_path: Path,
    future_path: Path,
    cutoff: str,
    *,
    max_gap: int = 168,
    settings: RuntimeSettings | None = None,
) -> None:
    """Prepare a bounded-gap series, observation flags and oracle weather.

    Args:
        snapshot_dir: Directory with raw snapshot.
        dataset_name: Name for output dataset.
        observations_path: Path to save observation flags.
        future_path: Path to save future covariates.
        cutoff: Last observed timestamp.
        max_gap: Maximum allowed gap in hours.
        settings: Runtime settings.

    Raises:
        ValueError: If data is invalid.
    """
    features = pd.read_parquet(snapshot_dir / "features.parquet")
    targets = pd.read_parquet(snapshot_dir / "targets.parquet")
    if features.empty or len(features) != len(targets):
        raise ValueError("Traffic features and targets must be nonempty and aligned.")
    if type(max_gap) is not int or max_gap < 0:
        raise ValueError("Maximum gap must be a non-negative integer.")
    required = ["date_time", "temp", "clouds_all"]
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
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"Traffic column {column!r} must be finite.")
    if (frame.traffic_volume.lt(0) | frame.traffic_volume.mod(1).ne(0)).any():
        raise ValueError("Traffic counts must be non-negative integers.")
    if not frame.clouds_all.between(0, 100).all():
        raise ValueError("Cloud cover must be between 0 and 100.")
    counts = frame.groupby("date_time").traffic_volume.nunique()
    if counts.gt(1).any():
        raise ValueError("Duplicate traffic timestamps have conflicting counts.")
    invalid_temp = int(frame.temp.le(0).sum())
    frame.loc[frame.temp.le(0), "temp"] = np.nan
    grouped = frame.groupby("date_time", sort=True).agg(
        traffic_volume=("traffic_volume", "first"),
        temp=("temp", "mean"),
        clouds_all=("clouds_all", "mean"),
    )
    gaps = grouped.index.to_series().diff().gt(pd.Timedelta(hours=max_gap + 1))
    segments = gaps.cumsum()
    cutoff_time = pd.Timestamp(cutoff)
    if cutoff_time.tz is not None or cutoff_time != cutoff_time.floor("h"):
        raise ValueError("Traffic cutoff must be timezone-naive and hourly aligned.")
    end = cutoff_time + pd.Timedelta(hours=TRAFFIC_USE_CASE.horizon)
    eligible = [
        group
        for _, group in grouped.groupby(segments)
        if group.index.min() <= cutoff_time and group.index.max() >= end
    ]
    if not eligible:
        raise ValueError(
            "No traffic segment contains the requested prediction horizon."
        )
    selected = eligible[-1]
    grid = pd.date_range(selected.index.min(), selected.index.max(), freq="h")
    result = selected.reindex(grid)
    observed = result.traffic_volume.notna()
    demo_window = (result.index > cutoff_time) & (result.index <= end)
    if (
        not observed.loc[demo_window].all()
        or result.loc[demo_window, ["temp", "clouds_all"]].isna().any().any()
    ):
        raise ValueError(
            "The demonstration horizon must have observed traffic and weather."
        )
    weather_missing = result[["temp", "clouds_all"]].isna().sum().to_dict()
    result[["temp", "clouds_all"]] = result[["temp", "clouds_all"]].ffill()
    if result[["temp", "clouds_all"]].isna().any().any():
        raise ValueError("Initial weather must be available within the segment.")
    last_observed = None
    values = result.traffic_volume.to_numpy(copy=True)
    for i, value in enumerate(values):
        if np.isnan(value):
            if i >= 168:
                values[i] = values[i - 168]
            elif last_observed is not None:
                values[i] = last_observed
            else:
                raise ValueError("Initial traffic count must be observed.")
        else:
            last_observed = value
    result["traffic_volume"] = values.astype("int64")
    result.index.name = "date_time"
    result = result.reset_index()
    result.insert(0, "station", "i94_westbound_301")
    result = TRAFFIC_USE_CASE.validate(result)
    flags = result[["station", "date_time"]].copy()
    flags["target_observed"] = observed.to_numpy()
    future = result.loc[
        result.date_time.gt(cutoff_time) & result.date_time.le(end),
        ["station", "date_time", *TRAFFIC_USE_CASE.dynamic_features],
    ]
    TRAFFIC_USE_CASE.validate_future(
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
    observations_path.parent.mkdir(parents=True, exist_ok=True)
    flags.to_parquet(observations_path, index=False)
    future_path.parent.mkdir(parents=True, exist_ok=True)
    future.to_parquet(future_path, index=False)
    audit = {
        "source_rows": len(frame),
        "unique_hours": len(grouped),
        "duplicate_rows": len(frame) - len(grouped),
        "out_of_order_rows": int(frame.date_time.diff().lt(pd.Timedelta(0)).sum()),
        "segments": int(segments.max()) + 1,
        "discarded_observed_hours": len(grouped) - len(selected),
        "segment_start": grid.min().isoformat(),
        "segment_end": grid.max().isoformat(),
        "imputed_targets": int((~observed).sum()),
        "imputed_weather": {key: int(value) for key, value in weather_missing.items()},
        "invalid_temperature_rows": invalid_temp,
        "max_gap": max_gap,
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
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--future", type=Path, required=True)
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--max-gap", type=int, default=168)
    args = parser.parse_args()
    fetch_uci_snapshot(args.dataset_id, args.snapshot_dir)
    prepare_traffic(
        args.snapshot_dir,
        args.dataset_name,
        args.observations,
        args.future,
        args.cutoff,
        max_gap=args.max_gap,
    )


if __name__ == "__main__":
    main()
