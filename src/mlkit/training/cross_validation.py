"""Temporal, stratified, and random cross-validation fold construction."""

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from mlkit.use_cases import UseCase


def make_early_stopping_split(
    y: np.ndarray,
    metadata: pd.DataFrame,
    *,
    strategy: str,
    task: str,
    target_classes: tuple[int, ...],
    time_column: str | None,
    group_column: str | None,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split one training partition into fitting and early-stopping rows.

    The stopping set approximates 20% of rows while preserving time or group
    boundaries. Returned indices are positional, independent of frame indices.

    Args:
        y: Target array.
        metadata: DataFrame with time/group info.
        strategy: Split strategy ("random", "temporal", etc.).
        task: Task type ("classification", "regression", etc.).
        target_classes: Optional classes for classification tasks.
        time_column: Name of time column for temporal splits.
        group_column: Name of group column for group splits.
        random_state: Seed for randomness.
    Returns:
        train and stop indices
    """
    labels = np.asarray(y)
    error = (
        f"Cannot create a valid early-stopping split for '{strategy}'; "
        "provide more/suitable training data which fits the strategy requirements "
        "or disable model.early_stopping."
    )
    if labels.ndim != 1 or len(labels) != len(metadata) or pd.isna(labels).any():
        raise ValueError(error)
    positions = np.arange(len(labels))
    expected_classes = set(target_classes)
    if task == "classification" and set(labels) != expected_classes:
        raise ValueError(error)

    def valid(train: np.ndarray, stop: np.ndarray) -> bool:
        return bool(
            len(train)
            and len(stop)
            and (
                task != "classification"
                or (
                    set(labels[train]) == expected_classes
                    and set(labels[stop]) == expected_classes
                )
            )
        )

    if strategy in {"random", "stratified_random"}:
        try:
            train, stop = train_test_split(
                positions,
                test_size=0.2,
                random_state=random_state,
                stratify=labels if strategy == "stratified_random" else None,
            )
        except ValueError as exc:
            raise ValueError(error) from exc
        if not valid(train, stop):
            raise ValueError(error)
        return train, stop

    split_column = time_column if strategy == "temporal" else group_column
    if strategy not in {"temporal", "group_random"} or split_column not in metadata:
        raise ValueError(error)
    split_values = metadata[split_column]
    if strategy == "temporal":
        split_values = pd.to_datetime(split_values, errors="coerce", utc=True)
    if split_values.isna().any():
        raise ValueError(error)
    groups = np.asarray(sorted(split_values.unique()))
    if len(groups) < 2:
        raise ValueError(error)
    if strategy == "group_random":
        groups = np.random.default_rng(random_state).permutation(groups)
    group_indices = pd.Index(groups).get_indexer(split_values)
    group_sizes = np.bincount(group_indices, minlength=len(groups))
    cumulative = np.cumsum(group_sizes)
    class_counts = np.array(
        [
            np.bincount(group_indices, weights=(labels == label), minlength=len(groups))
            for label in target_classes
        ],
        dtype=int,
    ).reshape(len(target_classes), len(groups))
    cumulative_classes = np.cumsum(class_counts, axis=1)
    candidates = []
    for boundary in range(1, len(groups)):
        before = cumulative[boundary - 1]
        stop_size = len(labels) - before if strategy == "temporal" else before
        before_classes = cumulative_classes[:, boundary - 1]
        if task == "classification" and (
            np.any(before_classes == 0)
            or np.any(before_classes == cumulative_classes[:, -1])
        ):
            continue
        candidates.append((abs(stop_size - len(labels) * 0.2), boundary))
    if not candidates:
        raise ValueError(error)
    _, boundary = min(candidates)
    stop_mask = (
        group_indices >= boundary
        if strategy == "temporal"
        else group_indices < boundary
    )
    return positions[~stop_mask], positions[stop_mask]


def make_temporal_cv_splits(
    df: pd.DataFrame,
    *,
    target_column: str,
    time_column: str,
    n_splits: int,
    target_classes: tuple[int, ...] = (0, 1),
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create expanding historical folds while keeping timestamp groups intact.

    Args:
        df: Training dataframe containing the target and timestamp columns.
        target_column: Column containing the target labels.
        time_column: Column defining chronological order.
        n_splits: Number of expanding-window folds.
        target_classes: Expected labels in each fold, or an empty tuple to
            disable class coverage checks.

    Returns:
        Scikit-learn-compatible train/calibration index pairs.

    Raises:
        ValueError: If columns, timestamps, labels, or split count are invalid.
    """
    if target_column not in df.columns:
        raise ValueError(f"Temporal CV target column '{target_column}' is missing.")
    if time_column not in df.columns:
        raise ValueError(f"Temporal CV time column '{time_column}' is missing.")
    if target_column == time_column:
        raise ValueError("Temporal CV target and time columns must be different.")
    timestamp_series = pd.to_datetime(
        df[time_column],
        errors="coerce",
        utc=True,
    )
    if timestamp_series.isna().any():
        raise ValueError("Temporal CV timestamps must be valid and non-missing.")
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("Temporal CV n_splits must be at least 2.")
    unique_timestamps = pd.Index(timestamp_series.drop_duplicates()).sort_values()
    if len(unique_timestamps) <= n_splits:
        raise ValueError(
            "Temporal CV requires more distinct timestamps than "
            f"n_splits ({len(unique_timestamps)} timestamps, "
            f"{n_splits} splits)."
        )

    splitter = TimeSeriesSplit(n_splits=n_splits)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    timestamp_array = timestamp_series.to_numpy()
    labels = df[target_column].to_numpy()
    for train_times, val_times in splitter.split(unique_timestamps):
        train_unique = unique_timestamps[train_times]
        val_unique = unique_timestamps[val_times]
        train_indices = np.flatnonzero(np.isin(timestamp_array, train_unique))
        val_indices = np.flatnonzero(np.isin(timestamp_array, val_unique))
        if target_classes and (
            set(labels[train_indices]) != set(target_classes)
            or set(labels[val_indices]) != set(target_classes)
        ):
            raise ValueError("Every temporal CV fold must contain all target classes.")
        splits.append((train_indices, val_indices))
    return splits


def make_stratified_random_cv_splits(
    df: pd.DataFrame,
    *,
    target_column: str,
    n_splits: int,
    random_state: int = 42,
    target_classes: tuple[int, ...] = (0, 1),
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create seeded stratified cross-validation folds.

    Args:
        df: Training records.
        target_column: Binary target column.
        n_splits: Number of folds.
        random_state: Seed for shuffled folds.
        target_classes: Expected labels that must appear in every fold.

    Returns:
        Positional train and validation indices for each fold.

    Raises:
        ValueError: If the target or folds are invalid.
    """
    if target_column not in df or df[target_column].isna().any():
        raise ValueError("Stratified CV requires a non-missing target.")
    counts = df[target_column].value_counts()
    if (
        set(counts.index) != set(target_classes)
        or n_splits < 2
        or counts.min() < n_splits
    ):
        raise ValueError("Stratified CV requires all classes in every fold.")
    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    return list(splitter.split(df, df[target_column]))


def make_cv_splits(
    use_case: UseCase,
    df: pd.DataFrame,
    *,
    n_splits: int,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create cross-validation folds using the use-case split strategy.

    Args:
        use_case: Contract defining the target, strategy, time and group columns.
        df: Training records.
        n_splits: Number of folds.
        random_state: Seed used for random folds.

    Returns:
        Positional train and validation indices for each fold.

    Raises:
        ValueError: If the strategy or its required data is invalid.
    """
    if use_case.split_strategy == "temporal":
        if use_case.time_column is None:
            raise ValueError("Temporal CV requires a time column.")
        return make_temporal_cv_splits(
            df,
            target_column=use_case.target_column,
            time_column=use_case.time_column,
            n_splits=n_splits,
            target_classes=(
                use_case.class_labels if use_case.task == "classification" else ()
            ),
        )
    if use_case.split_strategy == "stratified_random":
        return make_stratified_random_cv_splits(
            df,
            target_column=use_case.target_column,
            n_splits=n_splits,
            random_state=random_state,
            target_classes=use_case.class_labels,
        )
    if use_case.split_strategy == "random":
        if use_case.target_column not in df or df[use_case.target_column].isna().any():
            raise ValueError("Random CV requires a non-missing target.")
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(splitter.split(df))
    if use_case.split_strategy == "group_random":
        group_column = use_case.group_column
        if (
            group_column is None
            or group_column not in df
            or df[group_column].isna().any()
            or use_case.target_column not in df
            or df[use_case.target_column].isna().any()
        ):
            raise ValueError("Group CV requires non-missing groups and targets.")
        groups = np.array(sorted(df[group_column].unique()))
        if n_splits < 2 or len(groups) < n_splits:
            raise ValueError("Group CV requires at least one group per fold.")
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        values = df[group_column].to_numpy()
        return [
            (
                np.flatnonzero(np.isin(values, groups[train])),
                np.flatnonzero(np.isin(values, groups[validation])),
            )
            for train, validation in splitter.split(groups)
        ]
    raise ValueError(f"Unknown cross-validation strategy: {use_case.split_strategy}")
