"""Fetch and prepare feature and target DataFrames from the UCI repository."""

import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeGuard

import pandas as pd

from mlkit.config.settings import RuntimeSettings
from mlkit.data.deduplication import deduplicate_prepared_data
from mlkit.data.forecast_preparation import UCIForecastingPreparation
from mlkit.data.forecast_preparation_pipeline import (
    prepare_forecast_frame,
    write_forecast_snapshot,
)
from mlkit.data.ingestion import normalize_strings
from mlkit.use_cases import ForecastingUseCase, UseCase

logger = logging.getLogger(__name__)

Scalar = str | int | float | bool


def fetch_uci_snapshot(
    dataset_id: int, snapshot_dir: Path, *, include_other: Sequence[str] = ()
) -> None:
    """Fetch and persist a UCI dataset's feature, target, ID and metadata tables.

    Args:
        dataset_id: UCI repository dataset identifier.
        snapshot_dir: Directory receiving the snapshot files.
        include_other: Names of UCI Other-role columns to include as features.

    Raises:
        ValueError: If the returned data tables are invalid or not aligned.
    """
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=dataset_id)
    features, targets = dataset.data.features, dataset.data.targets
    if (
        not isinstance(features, pd.DataFrame)
        or not isinstance(targets, pd.DataFrame)
        or features.empty
        or targets.empty
        or not features.index.equals(targets.index)
        or not features.columns.is_unique
        or not targets.columns.is_unique
    ):
        raise ValueError(
            "UCI features and targets must be nonempty aligned DataFrames."
        )
    ids = dataset.data.ids
    if ids is not None and (
        not isinstance(ids, pd.DataFrame)
        or ids.empty
        or not ids.index.equals(features.index)
        or not ids.columns.is_unique
    ):
        raise ValueError("UCI identifiers must be a nonempty aligned DataFrame.")
    if include_other:
        variables = getattr(dataset, "variables", None)
        original = getattr(dataset.data, "original", None)
        if (
            len(set(include_other)) != len(include_other)
            or not isinstance(variables, pd.DataFrame)
            or not {"name", "role"}.issubset(variables.columns)
            or not isinstance(original, pd.DataFrame)
            or not original.index.equals(features.index)
            or not original.columns.is_unique
        ):
            raise ValueError("UCI Other columns require unique names and aligned data.")
        for name in include_other:
            matches = variables.loc[variables["name"] == name, "role"]
            if (
                len(matches) != 1
                or matches.iloc[0] != "Other"
                or name not in original.columns
                or name in features.columns
                or name in targets.columns
                or (ids is not None and name in ids.columns)
            ):
                raise ValueError(f"Invalid UCI Other column '{name}'.")
        features = pd.concat([features, original.loc[:, list(include_other)]], axis=1)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(snapshot_dir / "features.parquet", index=False)
    targets.to_parquet(snapshot_dir / "targets.parquet", index=False)
    ids_path = snapshot_dir / "ids.parquet"
    if ids is None:
        ids_path.unlink(missing_ok=True)
    else:
        ids.to_parquet(ids_path, index=False)
    (snapshot_dir / "metadata.json").write_text(
        json.dumps(dataset.metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )
    dataset.variables.to_json(
        snapshot_dir / "variables.json", orient="records", indent=2
    )
    logger.info("Saved UCI dataset %s with %s rows.", dataset_id, len(features))


def prepare_uci_snapshot(
    snapshot_dir: Path,
    output_path: Path,
    *,
    target_mappings: Mapping[str, Mapping[Scalar, Scalar]] | None = None,
    use_case: UseCase | None = None,
    deduplicate: bool = False,
    select_target: str | None = None,
    column_renames: Mapping[str, str] | None = None,
    date_columns: Mapping[str, str] | None = None,
) -> None:
    """Store UCI snapshot data in a combined Parquet file,
    optionally mapping targets and validating it.

    Args:
        snapshot_dir: Directory containing feature, target and optional ID tables.
        output_path: Destination Parquet file.
        target_mappings: Explicit value mappings keyed by normalized target name.
        use_case: Optional single-target use-case contract for validation.
        deduplicate: Remove exact duplicate source rows after validation.
        select_target: Explicit normalized target to select from a multi-target table.
        column_renames: Explicit renames of normalized input columns.
        date_columns: Normalized column names and explicit datetime formats.

    Raises:
        ValueError: If the snapshot, mappings, or use-case targets are invalid.
    """
    features = pd.read_parquet(snapshot_dir / "features.parquet")
    targets = pd.read_parquet(snapshot_dir / "targets.parquet")
    ids_path = snapshot_dir / "ids.parquet"
    ids = pd.read_parquet(ids_path) if ids_path.exists() else None
    if features.empty or targets.empty or len(features) != len(targets):
        raise ValueError("UCI features and targets must be nonempty and aligned.")
    if ids is not None and (ids.empty or len(ids) != len(features)):
        raise ValueError("UCI identifiers must be nonempty and aligned.")
    tables = [features, *([ids] if ids is not None else []), targets]
    for table in tables:
        if not all(isinstance(name, str) for name in table.columns):
            raise ValueError("UCI column names must be strings.")
        table.columns = normalize_strings(table.columns)
        if not table.columns.is_unique:
            raise ValueError("Normalized UCI column names must be unique.")
    column_names = [name for table in tables for name in table.columns]
    if len(set(column_names)) != len(column_names):
        raise ValueError("UCI feature, identifier and target names must not overlap.")

    source = (
        pd.concat([table.reset_index(drop=True) for table in tables], axis=1)
        if deduplicate
        else None
    )
    renames = column_renames or {}
    if any(
        old not in column_names or not isinstance(new, str) or not new
        for old, new in renames.items()
    ):
        raise ValueError(
            "UCI column renames require existing names and nonempty destinations."
        )
    renamed_names = [renames.get(name, name) for name in column_names]
    if len(set(renamed_names)) != len(renamed_names):
        raise ValueError("UCI column renames must not produce duplicate names.")
    for table in tables:
        table.rename(columns=renames, inplace=True)
    if select_target is not None:
        if select_target not in targets.columns:
            raise ValueError(f"Unknown UCI target column '{select_target}'.")
        if use_case is not None and select_target != use_case.target_column:
            raise ValueError("Selected UCI target must match the use-case target.")
        targets = targets.loc[:, [select_target]].copy()
        tables = [features, *([ids] if ids is not None else []), targets]
    for column, date_format in (date_columns or {}).items():
        matches = [
            table
            for table in (features, ids, targets)
            if table is not None and column in table
        ]
        if len(matches) != 1 or not date_format:
            raise ValueError(f"Invalid UCI date column or format for '{column}'.")
        matches[0][column] = pd.to_datetime(
            matches[0][column], format=date_format, errors="raise"
        )
    if use_case is not None and list(targets.columns) != [use_case.target_column]:
        raise ValueError(
            f"Use case '{use_case.name}' requires one target column named "
            f"'{use_case.target_column}'."
        )
    for column, mapping in (target_mappings or {}).items():
        if column not in targets.columns:
            raise ValueError(f"Unknown UCI target column '{column}' in mapping.")
        if not mapping or any(
            not _is_scalar(value) for pair in mapping.items() for value in pair
        ):
            raise ValueError(f"Mapping for '{column}' requires non-null scalar values.")
        values = targets[column]
        if values.isna().any() or not values.isin(mapping).all():
            raise ValueError(f"Target '{column}' contains missing or unmapped values.")
        targets[column] = values.map(mapping)

    if use_case is not None and use_case.task == "classification":
        target = targets[use_case.target_column]
        if target.isna().any() or not target.isin(use_case.class_labels).all():
            raise ValueError(
                f"Use-case target labels must be among {use_case.class_labels}."
            )
    frame = pd.concat([table.reset_index(drop=True) for table in tables], axis=1)
    if use_case is not None:
        frame = use_case.validate(df=frame)
    if source is not None:
        frame = deduplicate_prepared_data(source, frame)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path=output_path, index=False)
    logger.info("Prepared UCI snapshot at '%s' with %s rows.", output_path, len(frame))


def _is_scalar(value: object) -> TypeGuard[Scalar]:
    return type(value) in {str, int, bool} or (
        type(value) is float and math.isfinite(value)
    )


def parse_target_mappings(
    entries: Sequence[Sequence[str]],
) -> dict[str, dict[Scalar, Scalar]]:
    """Parse target mappings containing JSON-encoded scalar values.

    Args:
        entries: Target name, source value, and result value for each mapping.

    Returns:
        Mappings keyed by target name.

    Raises:
        ValueError: If values are invalid or a source value is repeated.
    """
    mappings: dict[str, dict[Scalar, Scalar]] = {}
    for column, source_json, result_json in entries:
        try:
            source = json.loads(source_json)
            result = json.loads(result_json)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Target mapping values must be valid JSON scalars."
            ) from exc
        if not _is_scalar(source) or not _is_scalar(result):
            raise ValueError("Target mapping values must be non-null JSON scalars.")
        mapping = mappings.setdefault(column, {})
        if source in mapping:
            raise ValueError(f"Duplicate source value for target '{column}'.")
        mapping[source] = result
    return mappings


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
