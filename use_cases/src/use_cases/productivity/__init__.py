"""Garment manufacturing productivity regression."""

from typing import Annotated

from pydantic import Field

from mlkit.use_cases import ContinuousTargetValues, UseCase

from .features import CATEGORICAL_COLUMNS, ProductivityFeatureBuilder
from .schema import ProductivityInputFeatures

PRODUCTIVITY_USE_CASE = UseCase(
    name="productivity",
    description="Predict observed garment team productivity from recorded conditions.",
    task="regression",
    target_column="actual_productivity",
    feature_schema=ProductivityInputFeatures,
    feature_builder_factory=ProductivityFeatureBuilder,
    categorical_columns=CATEGORICAL_COLUMNS,
    split_strategy="temporal",
    time_column="date",
    target_values=ContinuousTargetValues(
        Annotated[float, Field(ge=0, allow_inf_nan=False)]
    ),
)

__all__ = [
    "PRODUCTIVITY_USE_CASE",
    "ProductivityFeatureBuilder",
    "ProductivityInputFeatures",
]
