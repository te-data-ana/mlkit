"""RT-IoT2022 network traffic multiclass use case."""

from mlkit.use_cases.base import ClassTargetValues, UseCase

from .features import CATEGORICAL_COLUMNS, IotnwFeatureBuilder
from .schema import IotnwInputFeatures

IOT_NETWORK_USE_CASE = UseCase(
    name="iot_network",
    description="Multiclass task for IoT network traffic, with the aim to predict the type of traffic (type of attack/normal traffic).",
    task="classification",
    target_column="attack_type",
    feature_schema=IotnwInputFeatures,
    feature_builder_factory=IotnwFeatureBuilder,
    categorical_columns=CATEGORICAL_COLUMNS,
    split_strategy="stratified_random",
    time_column=None,
    index_column="id",
    metadata_fields={"id": int},
    target_values=ClassTargetValues(tuple(range(12))),
)

__all__ = ["IOT_NETWORK_USE_CASE", "IotnwFeatureBuilder", "IotnwInputFeatures"]
