"""Wine quality regression use case."""

from typing import Annotated

from pydantic import Field

from mlkit.use_cases import ContinuousTargetValues, UseCase

from .schema import WinequalInputFeatures

WINEQUAL_USE_CASE = UseCase(
    name="winequal",
    description="Predict wine quality from physicochemical measurements and color.",
    task="regression",
    target_column="quality",
    feature_schema=WinequalInputFeatures,
    categorical_columns=("color",),
    split_strategy="random",
    target_values=ContinuousTargetValues(
        Annotated[float, Field(ge=0, le=10, multiple_of=1, allow_inf_nan=False)]
    ),
)

__all__ = ["WINEQUAL_USE_CASE", "WinequalInputFeatures"]
