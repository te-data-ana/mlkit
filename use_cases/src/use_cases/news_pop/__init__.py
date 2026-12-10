"""Online news popularity regression."""

from typing import Annotated

from pydantic import Field

from mlkit.use_cases import ContinuousTargetValues, UseCase

from .schema import NewsPopInputFeatures

NEWS_POP_USE_CASE = UseCase(
    name="news_pop",
    description="Predict social media shares of an online news article.",
    task="regression",
    target_column="shares",
    feature_schema=NewsPopInputFeatures,
    split_strategy="random",
    target_values=ContinuousTargetValues(
        Annotated[float, Field(ge=0, multiple_of=1, allow_inf_nan=False)]
    ),
)

__all__ = ["NEWS_POP_USE_CASE", "NewsPopInputFeatures"]
