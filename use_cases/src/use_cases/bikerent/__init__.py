"""Hourly bicycle rental count regression use case."""

from typing import Annotated

from pydantic import Field

from mlkit.use_cases import ContinuousTargetValues, UseCase

from .features import CATEGORICAL_COLUMNS, BikerentFeatureBuilder
from .schema import BikerentInputFeatures

BIKERENT_USE_CASE = UseCase(
    name="bikerent",
    description="Predict the number of bicycles rented during an hour.",
    task="regression",
    target_column="cnt",
    feature_schema=BikerentInputFeatures,
    feature_builder_factory=BikerentFeatureBuilder,
    categorical_columns=CATEGORICAL_COLUMNS,
    split_strategy="temporal",
    time_column="dteday",
    target_values=ContinuousTargetValues(
        Annotated[float, Field(ge=0, allow_inf_nan=False)]
    ),
)

__all__ = ["BIKERENT_USE_CASE", "BikerentFeatureBuilder", "BikerentInputFeatures"]
