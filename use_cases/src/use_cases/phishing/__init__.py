from mlkit.models.features import IdentityFeatureBuilder
from mlkit.use_cases.base import UseCase

from .schema import PhishingInputFeatures

PHISHING_USE_CASE = UseCase(
    name="phishing",
    description="Binary classification task with the aim to predict the probability whether a URL is phishing (class 1) or not (class 0).",
    target_column="label",
    time_column=None,
    split_strategy="stratified_random",
    feature_schema=PhishingInputFeatures,
    feature_builder_factory=IdentityFeatureBuilder,
)

__all__ = [
    "PHISHING_USE_CASE",
    "PhishingInputFeatures",
]
