"""Define data, target, and adapter contracts for model use cases."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import GenericAlias
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, create_model
from sklearn.base import BaseEstimator

from mlkit.models import IdentityFeatureBuilder
from mlkit.use_cases._validation import normalized_chunks, validate_records


@dataclass(frozen=True)
class ClassTargetValues:
    """Ordered labels for a classification target."""

    classes: tuple[int, ...] = (0, 1)


@dataclass(frozen=True)
class ContinuousTargetValues:
    """Pydantic annotation for a continuous observed target."""

    annotation: Any = Annotated[float, Field(allow_inf_nan=False)]


@dataclass(frozen=True)
class UseCase:
    """Data and adapter contract for one classification or regression use case."""

    name: str
    description: str | None
    task: Literal["classification", "regression"]
    target_column: str = "target"
    feature_schema: type[BaseModel] = BaseModel
    feature_builder_factory: Callable[[], BaseEstimator] = IdentityFeatureBuilder
    categorical_columns: tuple[str, ...] = ()
    split_strategy: Literal[
        "temporal", "stratified_random", "random", "group_random"
    ] = "temporal"
    time_column: str | None = None
    index_column: str | None = None
    group_column: str | None = None
    metadata_fields: Mapping[str, Any] = field(default_factory=dict)
    target_values: ClassTargetValues | ContinuousTargetValues = field(
        default_factory=ClassTargetValues
    )

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Use-case name must not be empty.")
        if not self.target_column:
            raise ValueError("Use-case target column must not be empty.")
        if self.task not in {"classification", "regression"}:
            raise ValueError("Use-case task must be classification or regression.")
        if self.split_strategy not in {
            "temporal",
            "stratified_random",
            "random",
            "group_random",
        }:
            raise ValueError(
                "Use-case split strategy must be temporal, stratified_random, random or group_random."
            )
        if (
            self.task == "regression" and self.split_strategy == "stratified_random"
        ) or (self.task == "classification" and self.split_strategy == "random"):
            raise ValueError("Random split strategy must match the use-case task.")
        if self.time_column is not None and (
            not isinstance(self.time_column, str) or not self.time_column
        ):
            raise ValueError("Use-case time column must be nonempty text or None.")
        if self.split_strategy == "temporal" and self.time_column is None:
            raise ValueError("Temporal use cases require a nonempty time column.")
        if self.split_strategy == "group_random":
            if not self.group_column or self.group_column not in self.metadata_fields:
                raise ValueError(
                    "Group splits require a group column declared as metadata."
                )
        elif self.group_column is not None:
            raise ValueError("A group column is only supported for group splits.")
        if self.target_column == self.event_time_column:
            raise ValueError("Use-case target and time columns must be distinct.")
        if not self.feature_columns:
            raise ValueError("Use-case feature schema must not be empty.")
        if self.task == "classification":
            if not isinstance(self.target_values, ClassTargetValues):
                raise ValueError("Classification requires class target values.")
            classes = self.target_values.classes
            if (
                not isinstance(classes, tuple)
                or len(classes) < 2
                or any(type(value) is not int or value < 0 for value in classes)
                or len(set(classes)) != len(classes)
                or (len(classes) == 2 and classes != (0, 1))
            ):
                raise ValueError(
                    "Target classes must be distinct nonnegative integers; binary classes must be (0, 1)."
                )
        elif self.task == "regression":
            if not isinstance(self.target_values, ContinuousTargetValues):
                raise ValueError("Regression requires continuous target values.")
            adapter = TypeAdapter(self.target_values.annotation)
            if adapter.json_schema().get("type") != "number":
                raise ValueError("Regression target annotation must describe a number.")
            for value in (float("nan"), float("inf"), float("-inf")):
                try:
                    adapter.validate_python(value)
                except ValidationError:
                    continue
                raise ValueError(
                    "Regression target annotation must reject nonfinite values."
                )
        if not set(self.categorical_columns).issubset(self.feature_columns):
            raise ValueError("Categorical columns must be use-case features.")
        if {self.target_column, self.event_time_column}.intersection(
            self.feature_columns
        ):
            raise ValueError(
                "Use-case feature_columns must not include target or time columns."
            )
        reserved = set(self.feature_columns) | {
            self.target_column,
            self.event_time_column,
        }
        if reserved.intersection(self.metadata_fields):
            raise ValueError(
                "Metadata fields must not overlap features, target or time."
            )

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Return the feature names in schema order."""
        return tuple(self.feature_schema.model_fields)

    @property
    def class_labels(self) -> tuple[int, ...]:
        """Return ordered class labels for a classification use case.

        Raises:
            TypeError: If the use case has continuous target values.
        """
        if not isinstance(self.target_values, ClassTargetValues):
            raise TypeError("Regression use cases do not have class labels.")
        return self.target_values.classes

    @property
    def class_selection_strategy(self) -> Literal["max_f1", "argmax"] | None:
        """Return the class selection strategy implied by the target classes."""
        strategy = None
        if self.task == "classification":
            if len(self.class_labels) == 2:
                strategy = "max_f1"
            else:
                strategy = "argmax"
        return strategy

    @property
    def event_time_column(self) -> str:
        """Return the timestamp field used for serving and monitoring events."""
        return self.time_column if self.time_column is not None else "timestamp"

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate features and present metadata, filtering unknown columns.

        Pydantic error locations identify the zero-based DataFrame row position.
        The original index and recognized column order are preserved.

        Args:
            df: Records containing features and optional recognized metadata.

        Returns:
            Validated records with unknown columns removed and missing optional
            features populated from their schema defaults.

        Raises:
            ValueError: If columns are duplicated or required features are absent.
            pydantic.ValidationError: If a feature or metadata value is invalid.
        """
        if not df.columns.is_unique:
            raise ValueError("DataFrame columns must be unique.")
        missing = {
            name
            for name, info in self.feature_schema.model_fields.items()
            if info.is_required() and name not in df.columns
        }
        if missing:
            raise ValueError(f"Missing feature columns: {', '.join(sorted(missing))}.")

        feature_adapter: TypeAdapter[list[BaseModel]] = TypeAdapter(
            GenericAlias(list, self.feature_schema)
        )

        metadata_schema = self._metadata_schema(df.columns)
        metadata_adapter: TypeAdapter[list[BaseModel]] = TypeAdapter(
            GenericAlias(list, metadata_schema)
        )

        input_columns = [
            name
            for name in df.columns
            if name in self.feature_columns or name in metadata_schema.model_fields
        ]
        columns = input_columns + [
            name for name in self.feature_columns if name not in df.columns
        ]
        if df.empty:
            return df.loc[:, input_columns].reindex(columns=columns).copy()

        chunks = []
        for start, chunk in normalized_chunks(df.loc[:, input_columns]):
            chunks.append(
                self._validate_chunk(
                    chunk, start, columns, feature_adapter, metadata_adapter
                )
            )
        return pd.concat(chunks)

    def _metadata_schema(self, columns: pd.Index) -> type[BaseModel]:
        """Create a schema for the metadata columns present in a DataFrame.

        Args:
            columns: DataFrame column names to consider.

        Returns:
            A Pydantic model containing the recognized metadata fields.
        """
        metadata_types = {
            self.target_column: (
                self.target_values.annotation
                if isinstance(self.target_values, ContinuousTargetValues)
                else Literal.__getitem__(self.target_values.classes)
            ),
            self.event_time_column: datetime,
            **self.metadata_fields,
        }
        return create_model(
            "DataMetadata",
            **{
                name: (annotation, ...)
                for name, annotation in metadata_types.items()
                if name in columns
            },
        )

    def _validate_chunk(
        self,
        chunk: pd.DataFrame,
        start: int,
        columns: list[str],
        feature_adapter: TypeAdapter[list[BaseModel]],
        metadata_adapter: TypeAdapter[list[BaseModel]],
    ) -> pd.DataFrame:
        """Validate one chunk and reconstruct it with its original index.

        Args:
            chunk: Normalized input records.
            start: Zero-based position of the chunk in the original frame.
            columns: Desired output column order.
            feature_adapter: Validator for feature records.
            metadata_adapter: Validator for metadata records.

        Returns:
            Validated records with the original chunk index.
        """
        records = chunk.to_dict("records")
        feature_columns = [
            name for name in self.feature_columns if name in chunk.columns
        ]
        feature_records = (
            chunk[feature_columns].to_dict("records")
            if feature_columns
            else [{} for _ in records]
        )
        features = validate_records(feature_adapter, feature_records, start)
        metadata = validate_records(metadata_adapter, records, start)

        return pd.DataFrame(
            [
                feature.model_dump() | meta.model_dump()
                for feature, meta in zip(features, metadata)
            ],
            columns=columns,
            index=chunk.index,
        )

    def build_feature_builder(self) -> BaseEstimator:
        """Create a fresh scikit-learn-compatible feature transformer."""
        return self.feature_builder_factory()
