"""Parkinson's telemonitoring research regression."""

from typing import Annotated

from pydantic import Field

from mlkit.use_cases import ContinuousTargetValues, UseCase

from .schema import ParkinsonsInputFeatures

PARKINSONS_USE_CASE = UseCase(
    name="parkinsons",
    description="Estimate total UPDRS from voice measurements for research only.",
    task="regression",
    target_column="total_updrs",
    feature_schema=ParkinsonsInputFeatures,
    split_strategy="group_random",
    group_column="subject_id",
    metadata_fields={"subject_id": Annotated[int, Field(ge=1)]},
    target_values=ContinuousTargetValues(
        Annotated[float, Field(ge=0, allow_inf_nan=False)]
    ),
)

__all__ = ["PARKINSONS_USE_CASE", "ParkinsonsInputFeatures"]
