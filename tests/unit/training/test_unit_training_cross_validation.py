"""Test cross-validation during model training."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mlkit.training.cross_validation import (
    make_cv_splits,
    make_early_stopping_split,
    make_stratified_random_cv_splits,
    make_temporal_cv_splits,
)
from mlkit.use_cases import UseCase


def test_temporal_cv_folds_only_use_historical_observations() -> None:
    data = pd.DataFrame(
        {
            "reference_date": pd.date_range("2026-01-01", periods=12)[::-1],
            "target": np.tile([0, 1], 6),
        }
    )

    splits = make_temporal_cv_splits(
        data,
        target_column="target",
        time_column="reference_date",
        n_splits=3,
    )

    assert len(splits) == 3
    for historical_indices, val_indices in splits:
        historical_dates = data.iloc[historical_indices]["reference_date"]
        val_dates = data.iloc[val_indices]["reference_date"]
        assert historical_dates.max() < val_dates.min()


def test_temporal_cv_folds_keep_equal_timestamps_together() -> None:
    dates = pd.date_range("2026-01-01", periods=5).repeat(2)
    data = pd.DataFrame(
        {
            "reference_date": dates,
            "target": [0, 1] * 5,
        }
    )

    splits = make_temporal_cv_splits(
        data,
        target_column="target",
        time_column="reference_date",
        n_splits=2,
    )

    for historical_indices, val_indices in splits:
        historical_dates = data.iloc[historical_indices]["reference_date"]
        val_dates = data.iloc[val_indices]["reference_date"]
        assert historical_dates.max() < val_dates.min()
        assert set(historical_dates).isdisjoint(set(val_dates))
        assert data.iloc[historical_indices]["target"].nunique() == 2
        assert data.iloc[val_indices]["target"].nunique() == 2


@pytest.mark.parametrize(
    ("data", "target_column", "time_column", "n_splits", "error"),
    [
        (
            pd.DataFrame({"reference_date": pd.date_range("2026-01-01", periods=8)}),
            "target",
            "reference_date",
            2,
            "target column",
        ),
        (
            pd.DataFrame({"target": [0, 1] * 4}),
            "target",
            "reference_date",
            2,
            "time column",
        ),
        (
            pd.DataFrame(
                {
                    "target": [0, 1] * 4,
                    "reference_date": pd.date_range("2026-01-01", periods=8),
                }
            ),
            "target",
            "target",
            2,
            "must be different",
        ),
        (
            pd.DataFrame({"target": [0, 1] * 4, "reference_date": [None] * 8}),
            "target",
            "reference_date",
            2,
            "valid and non-missing",
        ),
        (
            pd.DataFrame(
                {
                    "target": [0, 1] * 4,
                    "reference_date": pd.date_range("2026-01-01", periods=8),
                }
            ),
            "target",
            "reference_date",
            1,
            "n_splits must be at least 2",
        ),
    ],
)
def test_temporal_cv_rejects_invalid_inputs(
    data: pd.DataFrame,
    target_column: str,
    time_column: str,
    n_splits: int,
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        make_temporal_cv_splits(
            data,
            target_column=target_column,
            time_column=time_column,
            n_splits=n_splits,
        )


@pytest.mark.parametrize(
    "labels",
    [
        [0] * 6 + [1] * 4,
        [0, 1] * 3 + [0] * 4,
    ],
)
def test_temporal_cv_rejects_single_class_in_any_fold(labels: list[int]) -> None:
    data = pd.DataFrame(
        {
            "target": labels,
            "reference_date": pd.date_range("2026-01-01", periods=len(labels)),
        }
    )

    with pytest.raises(ValueError, match="all target classes"):
        make_temporal_cv_splits(
            data,
            target_column="target",
            time_column="reference_date",
            n_splits=2,
        )


@pytest.mark.parametrize("strategy", ["stratified_random", "temporal", "group_random"])
def test_early_stopping_split_preserves_boundaries(strategy: str) -> None:
    labels = np.tile([0, 1], 40)
    metadata = pd.DataFrame(
        {
            "time": pd.date_range("2020-01-01", periods=40).repeat(2),
            "group": np.repeat(np.arange(40), 2),
        },
        index=[1] * 80,
    )
    kwargs = {
        "strategy": strategy,
        "task": "classification",
        "target_classes": (0, 1),
        "time_column": "time",
        "group_column": "group",
        "random_state": 3,
    }
    train, stop = make_early_stopping_split(y=labels, metadata=metadata, **kwargs)
    again = make_early_stopping_split(y=labels, metadata=metadata, **kwargs)
    np.testing.assert_array_equal(train, again[0])
    np.testing.assert_array_equal(stop, again[1])
    assert len(stop) == 16
    assert set(train).isdisjoint(stop)
    assert set(labels[train]) == set(labels[stop]) == {0, 1}
    if strategy == "temporal":
        assert metadata.iloc[train]["time"].max() < metadata.iloc[stop]["time"].min()
    if strategy == "group_random":
        assert set(metadata.iloc[train]["group"]).isdisjoint(
            metadata.iloc[stop]["group"]
        )


def test_early_stopping_split_rejects_missing_classes() -> None:
    with pytest.raises(ValueError, match="disable model.early_stopping"):
        make_early_stopping_split(
            y=np.array([0, 0, 1]),
            metadata=pd.DataFrame(index=range(3)),
            strategy="stratified_random",
            task="classification",
            target_classes=(0, 1),
            time_column=None,
            group_column=None,
            random_state=1,
        )


def test_regression_random_cv_is_seeded_and_disjoint(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    frame = regression_data_factory(40)
    folds = make_cv_splits(regression_use_case, frame, n_splits=4, random_state=12)
    again = make_cv_splits(regression_use_case, frame, n_splits=4, random_state=12)
    assert len(folds) == 4
    for (train, test), (other_train, other_test) in zip(folds, again):
        assert set(train).isdisjoint(test)
        assert set(train) | set(test) == set(range(len(frame)))
        np.testing.assert_array_equal(train, other_train)
        np.testing.assert_array_equal(test, other_test)
    assert sorted(np.concatenate([test for _, test in folds]).tolist()) == list(
        range(len(frame))
    )


def test_group_cv_keeps_subjects_disjoint_and_seeded(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    use_case = replace(
        regression_use_case,
        split_strategy="group_random",
        group_column="subject_id",
        metadata_fields={"subject_id": int},
    )
    frame = regression_data_factory(40)
    frame["subject_id"] = [index // 2 for index in range(len(frame))]
    shuffled = frame.sample(frac=1, random_state=8).reset_index(drop=True)
    folds = make_cv_splits(use_case, df=frame, n_splits=4, random_state=12)
    again = make_cv_splits(use_case, df=shuffled, n_splits=4, random_state=12)
    for (train, test), (_, shuffled_test) in zip(folds, again):
        assert set(frame.iloc[train]["subject_id"]).isdisjoint(
            frame.iloc[test]["subject_id"]
        )
        assert set(frame.iloc[test]["subject_id"]) == set(
            shuffled.iloc[shuffled_test]["subject_id"]
        )
    with pytest.raises(ValueError, match="group per fold"):
        make_cv_splits(use_case, frame, n_splits=21)
    with pytest.raises(ValueError, match="non-missing groups"):
        make_cv_splits(use_case, frame.drop(columns="subject_id"), n_splits=4)


def test_random_cv_is_seeded_stratified_without_timestamps(
    binary_use_case: UseCase,
) -> None:
    data = pd.DataFrame({"label": [0, 1] * 30})
    use_case = replace(
        binary_use_case,
        target_column="label",
        time_column=None,
        split_strategy="stratified_random",
    )
    splits = make_cv_splits(use_case, data, n_splits=3, random_state=5)
    again = make_cv_splits(use_case, data, n_splits=3, random_state=5)
    direct = make_stratified_random_cv_splits(
        df=data, target_column="label", n_splits=3, random_state=5
    )
    for (train, test), (other_train, other_test), (direct_train, direct_test) in zip(
        splits, again, direct
    ):
        assert np.array_equal(train, other_train)
        assert np.array_equal(test, other_test)
        assert np.array_equal(train, direct_train)
        assert np.array_equal(test, direct_test)
        assert set(data.iloc[test]["label"]) == {0, 1}
        assert set(train).isdisjoint(test)


@pytest.mark.parametrize("labels", [[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, None, 1]])
def test_random_cv_rejects_invalid_labels(labels: list[int | None]) -> None:
    data = pd.DataFrame({"label": labels})
    with pytest.raises(ValueError, match="Stratified CV"):
        make_stratified_random_cv_splits(data, target_column="label", n_splits=2)
