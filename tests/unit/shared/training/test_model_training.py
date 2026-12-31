from collections.abc import Callable

import pandas as pd
import pytest

from mlkit.config.schemas import (
    TrainingConfig,
)
from mlkit.training import train_model
from mlkit.use_cases import UseCase


@pytest.mark.unit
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


@pytest.mark.unit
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
