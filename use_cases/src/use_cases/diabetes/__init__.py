"""CDC Diabetes Health Indicators use-case contract."""

from mlkit.use_cases.base import UseCase

from .features import DiabetesFeatureBuilder
from .schema import DiabetesInputFeatures

DIABETES_USE_CASE = UseCase(
    name="diabetes",
    description="Binary classification task with the aim to predict the probability whether a patient has diabetes/is pre-diabetic (class 1) or healthy (class 0).",
    task="classification",
    target_column="diabetes_binary",
    feature_schema=DiabetesInputFeatures,
    feature_builder_factory=DiabetesFeatureBuilder,
    split_strategy="stratified_random",
    time_column=None,
    index_column="id",
    metadata_fields={"id": int},
)

__all__ = ["DIABETES_USE_CASE", "DiabetesFeatureBuilder", "DiabetesInputFeatures"]
