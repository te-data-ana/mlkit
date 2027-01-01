"""Synthetic use cases for tests."""

import numpy as np
import pandas as pd
from pydantic import BaseModel

from mlkit.models import IdentityFeatureBuilder
from mlkit.use_cases import UseCase


class UseCaseReuseAlternateInput(BaseModel):
    """Alternate input schema for use-case reuse tests."""

    amount: float
    category: str


USE_CASE_REUSE_ALTERNATE_USE_CASE = UseCase(
    name="alternate",
    description="Alternate use case",
    task="classification",
    target_column="label",
    time_column="event_date",
    feature_schema=UseCaseReuseAlternateInput,
    feature_builder_factory=IdentityFeatureBuilder,
    index_column="record_id",
    metadata_fields={"record_id": int},
)


def use_case_reuse_alternate_df(rows: int = 12) -> pd.DataFrame:
    """Build a synthetic dataset for an alternate use case."""
    return pd.DataFrame(
        {
            "amount": np.arange(rows, dtype=float),
            "category": ["even" if row % 2 == 0 else "odd" for row in range(rows)],
            "record_id": range(rows),
            "label": [row % 2 for row in range(rows)],
            "event_date": pd.date_range("2026-01-01", periods=rows),
        }
    )


class SignalFeatures(BaseModel):
    """Input schema for the synthetic signal use case."""

    signal: float


SIGNAL_USE_CASE = UseCase(
    name="signal",
    description="Signal use case",
    task="classification",
    target_column="target",
    time_column="reference_date",
    feature_schema=SignalFeatures,
    feature_builder_factory=IdentityFeatureBuilder,
)
