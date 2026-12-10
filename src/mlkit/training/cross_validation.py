"""Temporal, stratified, and random cross-validation fold construction."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit

from mlkit.use_cases import UseCase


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
