"""Reusable transformations for UCI forecasting snapshots."""

import json
import logging
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from mlkit.config.settings import RuntimeSettings
from mlkit.data.ingestion import normalize_strings
from mlkit.data.storage import write_parquet_dataset
from mlkit.forecasting.config import ForecastPreparationConfig
from mlkit.forecasting.preparation import UCIForecastingPreparation
from mlkit.use_cases import ForecastingUseCase

# Preserve the logger name used by the original UCI entry point.
logger = logging.getLogger("mlkit.data.uci")


def _read_snapshot(
    snapshot_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read UCI snapshot tables and check alignment.

    Args:
        snapshot_dir: Directory with features, targets, and optional ids.

    Returns:
        Inputs, features and targets dataframes.
    """
    features = pd.read_parquet(snapshot_dir / "features.parquet")
    targets = pd.read_parquet(snapshot_dir / "targets.parquet")
    ids_path = snapshot_dir / "ids.parquet"
    ids = pd.read_parquet(ids_path) if ids_path.exists() else None
    tables = [features, *([ids] if ids is not None else []), targets]
    if any(table.empty or len(table) != len(features) for table in tables):
        raise ValueError("UCI snapshot tables must be nonempty and aligned.")
    for table in tables:
        if not all(isinstance(name, str) for name in table.columns):
            raise ValueError("UCI column names must be strings.")
        table.columns = normalize_strings(table.columns)
        if not table.columns.is_unique:
            raise ValueError("Normalized UCI column names must be unique.")
    names = [name for table in tables for name in table.columns]
    if len(names) != len(set(names)):
        raise ValueError("UCI snapshot table column names must not overlap.")
    inputs = pd.concat([table.reset_index(drop=True) for table in tables[:-1]], axis=1)
    return inputs, features.reset_index(drop=True), targets.reset_index(drop=True)


def _validate_values(df: pd.DataFrame, use_case: ForecastingUseCase) -> pd.DataFrame:
    """Validate forecast targets and features.

    Args:
        df: Input dataframe.
        use_case: Forecasting use case.

    Returns:
        Validated dataframe.

    Raises:
        ValueError: If targets or features are invalid.
    """
    result = df.copy()
    target = use_case.target_column
    try:
        values = pd.to_numeric(result[target], errors="raise")
        if not np.isfinite(values.dropna().to_numpy(dtype=float)).all():
            raise ValueError("Forecast targets must be finite.")
    except (TypeError, ValueError) as exc:
        raise ValueError("Forecast targets must be finite numbers.") from exc
    if use_case.target_type == "count" and (
        values.dropna().lt(0).any() or values.dropna().mod(1).ne(0).any()
    ):
        raise ValueError("Forecast counts must be non-negative integers.")
    if use_case.target_type == "nonnegative_continuous" and values.dropna().lt(0).any():
        raise ValueError("Forecast targets must be non-negative.")
    result[target] = values
    columns = list(use_case.dynamic_feature_columns)
    if columns:
        for column in columns:
            result[column] = pd.to_numeric(result[column], errors="raise")
        use_case.validate_dynamic_features(result[columns], allow_missing=True)
    return result


def _target_gap_windows(
    group: pd.DataFrame,
    time_col: str,
    target_col: str,
    frequency: pd.Timedelta,
) -> Iterator[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Yield contiguous missing target windows on the observed grid.

    Args:
        group: Data for one series.
        time_col: Time column name.
        target_col: Target column name.
        frequency: Time step frequency.

    Yields:
        Start, end, and length of missing windows.
    """
    missing = group[target_col].isna().groupby(group[time_col], sort=True).any()
    if missing.empty:
        return

    start = missing.index[0]
    end = missing.index[-1]
    for timestamp in missing.index[~missing]:
        if timestamp > start:
            yield start, timestamp - frequency, int((timestamp - start) // frequency)
        if timestamp == end:
            return
        start = timestamp + frequency
    if start <= end:
        yield start, end, int((end - start) // frequency + 1)


def _target_gaps(
    group: pd.DataFrame,
    time_col: str,
    target_col: str,
    frequency: pd.Timedelta,
    horizon: int,
) -> tuple[list[dict[str, str | int]], dict[str, int | dict[str, int]]]:
    """Summarize target gaps and describe windows longer than the horizon.

    Args:
        group: Observations for one series.
        time_col: Timestamp column.
        target_col: Target column.
        frequency: Interval between expected observations.
        horizon: Forecast horizon used to classify gap lengths.

    Returns:
        Details of gaps longer than the horizon and counts, total steps, and
        maximum length for short and long gaps.
    """
    short = {"count": 0, "total_steps": 0, "max_length": 0}
    long = {"count": 0, "total_steps": 0, "max_length": 0}
    summary: dict[str, int | dict[str, int]] = {
        "horizon": horizon,
        "short": short,
        "long": long,
    }
    gaps: list[dict[str, str | int]] = []

    for start, end, length in _target_gap_windows(
        group, time_col, target_col, frequency
    ):
        category = long if length > horizon else short
        category["count"] += 1
        category["total_steps"] += length
        category["max_length"] = max(category["max_length"], length)
        if length > horizon:
            gaps.append(
                {"start": start.isoformat(), "end": end.isoformat(), "length": length}
            )
    return gaps, summary


def _audit(
    df: pd.DataFrame, use_case: ForecastingUseCase, origin: pd.Timestamp
) -> dict[str, object]:
    """Audit forecast data.

    Args:
        df: Input dataframe.
        use_case: Forecasting use case.
        origin: Reference timestamp.

    Returns:
        Audit summary.
    """
    series_col = use_case.series_column
    time_col = use_case.time_column
    target_col = use_case.target_column
    feature_cols = use_case.dynamic_feature_columns
    frequency = pd.Timedelta(to_offset(use_case.frequency).nanos, unit="ns")
    summaries = {}
    for series, group in df.groupby(series_col, sort=True):
        times = pd.DatetimeIndex(group[time_col])
        unique = times.unique()
        off_grid = (unique - origin) % frequency != pd.Timedelta(0)
        on_grid = unique[~off_grid]
        missing = 0
        if len(on_grid):
            expected_count = (on_grid.max() - on_grid.min()) // frequency + 1
            missing = int(expected_count - len(on_grid))
        target_gaps, target_gap_summary = _target_gaps(
            group=group.loc[(times - origin) % frequency == pd.Timedelta(0)],
            time_col=time_col,
            target_col=target_col,
            frequency=frequency,
            horizon=use_case.horizon,
        )
        summaries[series] = {
            "rows": len(group),
            "start": times.min().isoformat(),
            "end": times.max().isoformat(),
            "duplicate_timestamps": int(times.duplicated().sum()),
            "missing_timestamps": missing,
            "off_grid_timestamps": int(off_grid.sum()),
            "out_of_order_rows": int((group[time_col].diff() < pd.Timedelta(0)).sum()),
            "missing_values": {
                column: int(group[column].isna().sum())
                for column in (target_col, *feature_cols)
            },
            "target_gaps": target_gaps,
            "target_gap_summary": target_gap_summary,
        }
    return {"rows": len(df), "series": summaries}


def _resolve_duplicates(
    df: pd.DataFrame,
    use_case: ForecastingUseCase,
    spec: UCIForecastingPreparation,
) -> pd.DataFrame:
    """Resolve duplicate timestamps in the forecast frame.

    Args:
        df: Input dataframe.
        use_case: Forecasting use case.
        spec: Preparation spec.

    Returns:
        Dataframe with duplicates resolved.
    """
    target_col = use_case.target_column
    keys = [use_case.series_column, use_case.time_column]
    if spec.duplicates == "exact":
        df = df.drop_duplicates()
    if not df.duplicated(keys).any():
        return df
    if spec.duplicates != "aggregate":
        raise ValueError("Forecast history has duplicate series timestamps.")
    grouped = df.groupby(keys, sort=False, dropna=False)
    if grouped[target_col].nunique().gt(1).any():
        raise ValueError("Duplicate series timestamps have conflicting targets.")
    aggregations = {target_col: "first", **spec.feature_aggregation}
    result = grouped.agg(aggregations)
    value_columns = list(aggregations)
    missing = grouped[value_columns].agg(lambda values: values.isna().any())
    return result.mask(missing).reset_index()


def _impute_target_gaps(
    df: pd.DataFrame, use_case: ForecastingUseCase, max_target_gap: int
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fill eligible target gaps and return per-series imputation counts.

    Args:
        df: Forecast DataFrame.
        use_case: Forecasting use case.
        max_target_gap: Max gap to fill.

    Returns:
        Updated DataFrame and imputation counts.
    """
    series_col = use_case.series_column
    time_col = use_case.time_column
    target_col = use_case.target_column
    feature_cols = list(use_case.dynamic_feature_columns)
    frequency = pd.Timedelta(to_offset(use_case.frequency).nanos, unit="ns")
    frames = []
    counts = {}
    for series, group in df.groupby(series_col, sort=True):
        group = group.sort_values(time_col).set_index(time_col)
        inserted: list[dict[str, object]] = []
        filled_targets = 0
        filled_features = dict.fromkeys(feature_cols, 0)
        windows = _target_gap_windows(
            group.reset_index(), time_col, target_col, frequency
        )
        for start, end, length in windows:
            if length > max_target_gap or start == group.index[0]:
                continue
            previous = group.loc[start - frequency]
            times = pd.date_range(start, end, freq=frequency)
            existing = times.intersection(group.index)
            group.loc[existing, target_col] = previous[target_col]
            absent = times.difference(group.index)
            for timestamp in absent:
                row = {
                    series_col: series,
                    time_col: timestamp,
                    target_col: previous[target_col],
                }
                for column in feature_cols:
                    row[column] = previous[column]
                    if pd.notna(previous[column]):
                        filled_features[column] += 1
                inserted.append(row)
            filled_targets += length
        if inserted:
            group = pd.concat(
                [group.reset_index(), pd.DataFrame(inserted)], ignore_index=True
            )
        else:
            group = group.reset_index()
        frames.append(group)
        counts[series] = {
            "inserted_timestamps": len(inserted),
            "filled_targets": filled_targets,
            "filled_features": filled_features,
        }
    result = pd.concat(frames, ignore_index=True).loc[:, df.columns]
    return result, {
        "strategy": "forward_fill",
        "max_target_gap": max_target_gap,
        "series": counts,
    }


def prepare_forecast_frame(
    snapshot_dir: Path,
    use_case: ForecastingUseCase,
    spec: UCIForecastingPreparation,
    *,
    max_target_gap: int | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Transform and audit an aligned UCI snapshot with optional gap filling.

    Args:
        snapshot_dir: Directory containing the UCI snapshot tables.
        use_case: Forecasting contract.
        spec: Source mappings and preparation policies.
        max_target_gap: Maximum target gap length to forward-fill, in steps.

    Returns:
        The prepared long-format frame and its before-and-after audit.

    Raises:
        ValueError: If the source data or preparation specification is invalid.
    """
    if spec.use_case != use_case.name:
        raise ValueError("Preparation specification does not match the use case.")
    preparation = ForecastPreparationConfig(max_target_gap=max_target_gap)
    indicators = {
        output
        for mapping in spec.categorical_features.values()
        for output in mapping.values()
        if output is not None
    }
    if set(spec.dynamic_features.values()) | indicators != set(
        use_case.dynamic_feature_columns
    ):
        raise ValueError("Preparation dynamic features must match the use case.")
    inputs, source_features, targets = _read_snapshot(snapshot_dir)
    sources = set(spec.dynamic_features) | set(spec.categorical_features)
    target_features = set(spec.target_feature_columns)
    required = {spec.time_column, *(sources - target_features)}
    if spec.hour_column is not None:
        required.add(spec.hour_column)
    if not required.issubset(inputs.columns):
        raise ValueError("Snapshot is missing timestamp or dynamic feature columns.")
    if not target_features.issubset(targets.columns):
        raise ValueError("Snapshot is missing configured target-table features.")
    target_table = targets if spec.target_source == "targets" else source_features
    if not set(spec.target_series).issubset(target_table.columns):
        raise ValueError("Snapshot is missing configured target columns.")
    if spec.time_column in spec.dynamic_features:
        raise ValueError("Timestamp and dynamic feature source columns must differ.")
    times = pd.to_datetime(
        inputs[spec.time_column], format=spec.time_format, errors="raise"
    )
    if times.isna().any() or not pd.api.types.is_datetime64_dtype(times.dtype):
        raise ValueError("Timestamps must be non-null and timezone-naive.")
    if spec.hour_column is not None:
        hours = pd.to_numeric(inputs[spec.hour_column], errors="raise")
        if (
            hours.isna().any()
            or not np.isfinite(hours.to_numpy(dtype=float)).all()
            or not hours.between(0, 23).all()
            or hours.mod(1).ne(0).any()
            or not times.eq(times.dt.normalize()).all()
        ):
            raise ValueError(
                "Date and hour require midnight dates and integer hours 0-23."
            )
        times = times + pd.to_timedelta(hours, unit="h")
    origin = pd.Timestamp(spec.grid_origin)
    if pd.isna(origin) or origin.tz is not None:
        raise ValueError("Grid origin must be a timezone-naive timestamp.")
    source_inputs = pd.concat(
        [inputs, targets.loc[:, list(spec.target_feature_columns)]], axis=1
    )
    features = source_inputs.loc[:, list(spec.dynamic_features)].rename(
        columns=spec.dynamic_features
    )
    for column, mapping in spec.categorical_features.items():
        values = source_inputs[column]
        if not values.dropna().isin(mapping).all():
            raise ValueError(f"Unknown category in dynamic feature {column!r}.")
        for category, output in mapping.items():
            if output is not None:
                features[output] = (
                    values.eq(category).astype(float).where(values.notna())
                )
    target_col = use_case.target_column
    time_col = use_case.time_column
    series_col = use_case.series_column
    frames = []
    for source, series_id in spec.target_series.items():
        df = features.copy()
        df.insert(0, target_col, target_table[source])
        df.insert(0, time_col, times)
        df.insert(0, series_col, series_id)
        frames.append(df)
    source = _validate_values(
        df=pd.concat(frames, ignore_index=True),
        use_case=use_case,
    )
    before = _audit(df=source, use_case=use_case, origin=origin)
    if any(item["off_grid_timestamps"] for item in before["series"].values()):
        raise ValueError(f"Timestamps are off-grid: {before}")
    result = _resolve_duplicates(df=source, use_case=use_case, spec=spec)
    removed_rows = len(source) - len(result)
    imputation = None
    if preparation.max_target_gap is not None:
        result, imputation = _impute_target_gaps(
            df=result,
            use_case=use_case,
            max_target_gap=preparation.max_target_gap,
        )
    result = _validate_values(df=result, use_case=use_case)
    result = result.sort_values([series_col, time_col]).reset_index(drop=True)
    after = _audit(df=result, use_case=use_case, origin=origin)
    audit = {
        "source_rows": len(inputs),
        "before": before,
        "after": after,
        "removed_rows": removed_rows,
    }
    if imputation is not None:
        audit["imputation"] = imputation
    return result, audit


def write_forecast_snapshot(
    df: pd.DataFrame,
    audit: dict[str, object],
    dataset_name: str,
    use_case: ForecastingUseCase,
    settings: RuntimeSettings,
) -> None:
    """Replace a prepared snapshot and write its audit without old partitions.

    Args:
        df: Prepared forecasting observations.
        audit: Before-and-after source quality audit.
        dataset_name: Relative destination below the data directory.
        use_case: Forecasting contract containing the timestamp column.
        settings: Runtime data-directory settings.

    Raises:
        ValueError: If the destination is outside the data directory.
    """
    name = Path(dataset_name)
    if (
        name.is_absolute()
        or not name.parts
        or any(part in (".", "..") for part in name.parts)
    ):
        raise ValueError(
            "Dataset name must be a relative path below the data directory."
        )
    root = settings.data_dir.resolve()
    destination = root / name
    if not destination.resolve().is_relative_to(root) or destination.is_symlink():
        raise ValueError("Dataset path must remain below the data directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        temp_dir = Path(temp)
        staging_settings = settings.model_copy(update={"data_dir": temp_dir})
        write_parquet_dataset(
            df=df,
            dataset_name="snapshot",
            timestamp_column=use_case.time_column,
            settings=staging_settings,
        )
        staged = temp_dir / "snapshot"
        backup = temp_dir / "previous"
        if destination.exists():
            os.replace(src=destination, dst=backup)
        try:
            os.replace(src=staged, dst=destination)
        except OSError:
            if backup.exists():
                os.replace(src=backup, dst=destination)
            raise
    audit_path = root / f"{dataset_name}.audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def prepare_uci_forecasting_snapshot(
    snapshot_dir: Path,
    dataset_name: str,
    *,
    use_case: ForecastingUseCase,
    preparation: UCIForecastingPreparation,
    max_target_gap: int | None = None,
    settings: RuntimeSettings | None = None,
) -> None:
    """Audit and reshape a UCI snapshot into prepared forecasting history.

    Args:
        snapshot_dir: Directory with raw snapshot files.
        dataset_name: Name of the month-partitioned Parquet dataset under the
            data directory; the audit file is written beside it as
            ``<dataset_name>.audit.json``.
        use_case: Forecasting contract for validation.
        preparation: Source layout and preparation policies.
        max_target_gap: Maximum target gap length to forward-fill, in steps.
        settings: Runtime snapshot used to locate the dataset.

    Raises:
        ValueError: If the snapshot or preparation specification is invalid.
    """
    result, audit = prepare_forecast_frame(
        snapshot_dir=snapshot_dir,
        use_case=use_case,
        spec=preparation,
        max_target_gap=max_target_gap,
    )
    write_forecast_snapshot(
        df=result,
        audit=audit,
        dataset_name=dataset_name,
        use_case=use_case,
        settings=settings or RuntimeSettings(),
    )
    logger.info("Prepared UCI dataset '%s' with %s rows.", dataset_name, len(result))
