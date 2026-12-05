"""Fixtures for preprocessing and model pipeline tests."""

import pandas as pd
import pytest


@pytest.fixture
def sample_features_df(sample_training_df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature subset with missing values for preprocessing tests."""
    df = sample_training_df.iloc[:5][
        [
            "tenure",
            "contract_length",
            "usage_frequency",
            "last_interaction",
            "total_spend",
            "support_calls",
            "payment_delay",
        ]
    ].copy()
    df.loc[df.index[-1], "contract_length"] = None
    df.loc[df.index[-1], "usage_frequency"] = 5
    df["contract_length"] = df["contract_length"].astype("str")
    return df


@pytest.fixture
def sample_training_data(
    sample_features_df: pd.DataFrame,
    sample_training_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    X = sample_features_df.copy()
    y = sample_training_df.loc[X.index, "label"].copy()
    return X, y
