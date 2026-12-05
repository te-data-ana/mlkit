"""Secondary Mushroom binary-classification use case."""

from mlkit.use_cases.base import UseCase

from .features import MushroomFeatureBuilder
from .schema import MushroomInputFeatures

MUSHROOM_USE_CASE = UseCase(
    name="mushroom",
    description="Binary classification task with the aim to predict the probability whether a mushroom is edible (class 1) or poisonous/unknown (class 0).",
    target_column="class",
    time_column=None,
    split_strategy="stratified_random",
    feature_schema=MushroomInputFeatures,
    feature_builder_factory=MushroomFeatureBuilder,
)

__all__ = ["MUSHROOM_USE_CASE", "MushroomFeatureBuilder", "MushroomInputFeatures"]
