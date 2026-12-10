"""Concrete compressive strength regression use case."""

from typing import Annotated

from pydantic import Field

from mlkit.models.features import IdentityFeatureBuilder
from mlkit.use_cases import ContinuousTargetValues, UseCase

from .schema import ConcreteInputFeatures

CONCRETE_USE_CASE = UseCase(
    name="concrete",
    description="Predict concrete compressive strength in MPa from mixture composition and age.",
    task="regression",
    target_column="concrete_compressive_strength",
    feature_schema=ConcreteInputFeatures,
    feature_builder_factory=IdentityFeatureBuilder,
    split_strategy="random",
    target_values=ContinuousTargetValues(
        Annotated[float, Field(gt=0, allow_inf_nan=False)]
    ),
)

__all__ = ["CONCRETE_USE_CASE", "ConcreteInputFeatures"]
