"""RT-IoT2022 network traffic multiclass use case."""

from mlkit.use_cases.base import UseCase

from .features import CATEGORICAL_COLUMNS, IotnwFeatureBuilder
from .schema import IotnwInputFeatures

IOT_NETWORK_USE_CASE = UseCase(
    name="iot_network",
    description="Multiclass task for IoT network traffic, with the aim to predict the type of traffic (type of attack/normal traffic).",
    target_column="attack_type",
    time_column=None,
    split_strategy="stratified_random",
    feature_schema=IotnwInputFeatures,
    feature_builder_factory=IotnwFeatureBuilder,
    target_classes=tuple(range(12)),
    categorical_columns=CATEGORICAL_COLUMNS,
    index_column="id",
    metadata_fields={"id": int},
)

__all__ = ["IOT_NETWORK_USE_CASE", "IotnwFeatureBuilder", "IotnwInputFeatures"]
