from collections.abc import Callable
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from mlkit.config.schemas import TrainingConfig, TrainingSeedOverrides
from mlkit.config.tuning import TuningConfig
from mlkit.training import model_training, tuning
from mlkit.training.cross_validation import (
    make_cv_splits,
    make_early_stopping_split,
    make_stratified_random_cv_splits,
)
from mlkit.training.model_training import train_model
from mlkit.training.tuning import optimize_hyperparameters
from mlkit.use_cases import UseCase


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
@pytest.mark.parametrize("labels", [[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, None, 1]])
def test_random_cv_rejects_invalid_labels(labels: list[int | None]) -> None:
    data = pd.DataFrame({"label": labels})
    with pytest.raises(ValueError, match="Stratified CV"):
        make_stratified_random_cv_splits(data, target_column="label", n_splits=2)


@pytest.mark.integration
def test_training_threshold_holdout_and_random_calibration(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = pd.concat([temporal_sample_training_df] * 8, ignore_index=True)
    train, test = data.iloc[:60], data.iloc[60:]
    config = replace(
        config_factory(model_alias="dt"),
        random_state=17,
        seed_overrides=TrainingSeedOverrides(training=23, model=31),
    )
    use_case = replace(
        binary_use_case, time_column=None, split_strategy="stratified_random"
    )
    fit_df, validation_df = train.iloc[:48], train.iloc[48:]
    assert set(fit_df.index).isdisjoint(validation_df.index)
    calls = []
    original = model_training.fit_estimator

    def track_fit(**kwargs: Any) -> BaseEstimator:
        calls.append((set(kwargs["train_df"].index), kwargs["random_state"]))
        return original(**kwargs)

    monkeypatch.setattr(model_training, "fit_estimator", track_fit)
    result = train_model(
        use_case=use_case,
        config=config,
        fit_df=fit_df,
        validation_df=validation_df,
        test_df=test,
        calibration_method="sigmoid",
    )
    assert calls == [(set(fit_df.index), 23)]
    assert result.model_config["random_state"] == 31
    assert calls[0][0].isdisjoint(validation_df.index)
    assert result.threshold_data == "validation split"
    assert 0 <= result.threshold <= 1


@pytest.mark.integration
def test_random_tuning_without_time_column(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = pd.concat([temporal_sample_training_df] * 8, ignore_index=True)
    data = data.drop(columns="reference_date")
    config = replace(
        config_factory(model_alias="dt"),
        random_state=17,
        seed_overrides=TrainingSeedOverrides(training=23, model=31),
        tuning=TuningConfig(n_trials=2, n_splits=2),
    )
    sampler = Mock(wraps=tuning.optuna.samplers.TPESampler)
    cv_splits = Mock(wraps=tuning.make_cv_splits)
    create_model = Mock(wraps=tuning.create_model)
    monkeypatch.setattr(tuning.optuna.samplers, "TPESampler", sampler)
    monkeypatch.setattr(tuning, "make_cv_splits", cv_splits)
    monkeypatch.setattr(tuning, "create_model", create_model)
    use_case = replace(
        binary_use_case, time_column=None, split_strategy="stratified_random"
    )
    result = optimize_hyperparameters(use_case, config, data)
    assert result.n_trials == 2
    sampler.assert_called_once_with(seed=23)
    assert cv_splits.call_args.kwargs["random_state"] == 23
    assert all(
        call.kwargs["random_state"] == 31 for call in create_model.call_args_list
    )
    assert np.isfinite(result.best_score)
