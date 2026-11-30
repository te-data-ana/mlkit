from mlkit.use_cases.base import UseCase

from .features import ChurnFeatureBuilder
from .schema import ChurnInputFeatures

CHURN_USE_CASE = UseCase(
    name="churn",
    description="Binary classification task with the aim to predict the probability if a customer will churn (class 1) or not (class 0).",
    target_column="churn",
    time_column="reference_date",
    split_strategy="temporal",
    feature_schema=ChurnInputFeatures,
    feature_builder_factory=ChurnFeatureBuilder,
    index_column="customer_id",
    metadata_fields={"customer_id": int},
)

__all__ = ["CHURN_USE_CASE", "ChurnFeatureBuilder", "ChurnInputFeatures"]
