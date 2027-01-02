"""Test randomized classification training workflows."""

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
from mlkit.training import model_training
from mlkit.training.model_training import train_model
from mlkit.tuning import training as tuning
from mlkit.tuning.training import optimize_hyperparameters
from mlkit.use_cases import UseCase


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
