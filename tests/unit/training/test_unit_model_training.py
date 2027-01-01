from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from sklearn.svm import SVC, LinearSVC

from mlkit.config.schemas import (
    TrainingConfig,
)
from mlkit.training import train_model
from mlkit.training.model_training import fit_estimator
from mlkit.use_cases import UseCase
from tests.support.cases import SIGNAL_USE_CASE


@pytest.mark.parametrize("classifier", [LinearSVC(), SVC(kernel="rbf")])
def test_uncalibrated_svm_is_rejected(classifier: LinearSVC | SVC) -> None:
    train_df = pd.DataFrame(
        {
            "signal": np.arange(8, dtype=float),
            "target": [0, 1] * 4,
            "reference_date": pd.date_range("2026-01-01", periods=8),
        }
    )

    with pytest.raises(ValueError, match="set calibration_method"):
        fit_estimator(
            estimator=classifier,
            train_df=train_df,
            use_case=SIGNAL_USE_CASE,
            method="none",
        )


def test_train_rejects_unknown_classifier(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
) -> None:

    cfg = config_factory(model_alias="invalid")

    with pytest.raises(ValueError, match="Unknown model alias"):
        train_df = temporal_sample_training_df.iloc[:6]
        test_df = temporal_sample_training_df.iloc[6:]
        train_model(
            config=cfg,
            fit_df=train_df.iloc[:4],
            validation_df=train_df.iloc[4:],
            test_df=test_df,
            use_case=binary_use_case,
        )


def test_train_rejects_missing_use_case_feature(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    sample_training_df: pd.DataFrame,
) -> None:
    cfg = config_factory(model_alias="dt")
    train_df = sample_training_df.drop(columns="age")

    with pytest.raises(
        ValueError,
        match="Training data is missing required use-case feature columns: age",
    ):
        train_model(
            config=cfg,
            fit_df=train_df.iloc[:5],
            validation_df=train_df.iloc[5:7],
            test_df=train_df.iloc[7:],
            use_case=binary_use_case,
        )
