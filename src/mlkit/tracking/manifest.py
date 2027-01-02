"""Contracts for selecting and scoring an exact trained model."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import TypeAdapter

from mlkit.config.forecasting import ForecastFeatures, FourierSpec
from mlkit.use_cases import (
    ClassTargetValues,
    ContinuousTargetValues,
    ForecastingUseCase,
    UseCase,
)
from mlkit.use_cases.forecasting import ForecastTargetType

if TYPE_CHECKING:
    from mlflow.models.model import ModelInfo


@dataclass(frozen=True)
class LoggedModelReference:
    """Identity and URI of an MLflow logged model."""

    model_uri: str
    model_uuid: str

    @classmethod
    def from_model_info(cls, model_info: ModelInfo) -> LoggedModelReference:
        """Create a reference from the logged model metadata.

        Args:
            model_info: MLflow information containing the model URI and ID.

        Returns:
            A reference to the logged model.
        """
        return cls(model_uri=model_info.model_uri, model_uuid=model_info.model_uuid)


@dataclass(frozen=True)
class ManifestRun:
    """Identity of the training run."""

    run_id: str


@dataclass(frozen=True)
class ManifestModel:
    """Use case and exact logged or registered model identity."""

    use_case: str
    model_name: str
    model_version: int | None
    model_reference: LoggedModelReference


def target_values_snapshot(use_case: UseCase) -> dict[str, Any]:
    """Return a JSON-compatible snapshot of the use-case target values.

    Args:
        use_case: Contract defining classification or continuous target values.

    Returns:
        Target kind and class labels or a JSON schema.

    Raises:
        ValueError: If the target value specification is unsupported.
    """
    if isinstance(use_case.target_values, ClassTargetValues):
        return {"kind": "classes", "classes": list(use_case.target_values.classes)}
    if isinstance(use_case.target_values, ContinuousTargetValues):
        return {
            "kind": "continuous",
            "schema": TypeAdapter(use_case.target_values.annotation).json_schema(),
        }
    raise ValueError("Unsupported use-case target values.")


@dataclass(frozen=True)
class ManifestTraining:
    """Serializable snapshot of the model's prediction contract."""

    task: Literal["classification", "regression"]
    target_column: str
    target_values: dict[str, Any]
    class_selection_strategy: str | None
    threshold: float | None

    @classmethod
    def from_use_case(
        cls, use_case: UseCase, threshold: float | None
    ) -> ManifestTraining:
        """Snapshot a use-case contract and the trained decision threshold.

        Args:
            use_case: Contract defining the prediction task and target.
            threshold: Trained classification threshold, if applicable.

        Returns:
            Serializable training contract.
        """
        return cls(
            task=use_case.task,
            target_column=use_case.target_column,
            target_values=target_values_snapshot(use_case),
            class_selection_strategy=use_case.class_selection_strategy,
            threshold=threshold,
        )


@dataclass(frozen=True)
class TrainingManifest:
    """Select an exact model and its prediction contract."""

    run: ManifestRun
    model: ManifestModel
    training: ManifestTraining

    def to_dict(self) -> dict[str, Any]:
        """Return the manifest as a validated JSON-compatible dictionary."""
        prediction = {
            "task": self.training.task,
            "target_column": self.training.target_column,
            "target_values": self.training.target_values,
        }
        if self.training.task == "classification":
            prediction.update(
                class_selection_strategy=self.training.class_selection_strategy,
                threshold=self.training.threshold,
            )
        elif (
            self.training.class_selection_strategy is not None
            or self.training.threshold is not None
        ):
            raise ValueError("Regression manifest has invalid prediction metadata.")
        payload = {
            "run_id": self.run.run_id,
            "use_case": self.model.use_case,
            "model": {
                "name": self.model.model_name,
                "version": self.model.model_version,
                "uri": self.model.model_reference.model_uri,
                "id": self.model.model_reference.model_uuid,
            },
            "prediction": prediction,
        }
        self._from_dict(payload)
        return payload

    def serialize(self) -> str:
        """Serialize validated manifest contents as formatted JSON."""
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def write(self, path: Path) -> None:
        """Write the manifest to a JSON file.

        Args:
            path: Destination file; parent directories are created as needed.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.serialize(), encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> TrainingManifest:
        """Read and validate a manifest from JSON.

        Args:
            path: JSON manifest file.

        Returns:
            Validated training manifest.
        """
        return cls._from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def _from_dict(cls, payload: Any) -> TrainingManifest:
        """Validate a decoded training manifest and construct its contract.

        Args:
            payload: Decoded JSON value.

        Returns:
            Validated training manifest.

        Raises:
            TypeError: If required objects have invalid types.
            ValueError: If identity or prediction metadata is invalid.
        """
        if not isinstance(payload, dict):
            raise TypeError("Training manifest must be a JSON object.")
        model = payload.get("model")
        prediction = payload.get("prediction")
        if not isinstance(model, dict) or not isinstance(prediction, dict):
            raise TypeError("Training manifest requires model and prediction objects.")
        for value in (
            payload.get("run_id"),
            payload.get("use_case"),
            model.get("name"),
            model.get("uri"),
            model.get("id"),
            prediction.get("target_column"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Training manifest has a missing or invalid identity.")
        if "version" not in model or (
            model["version"] is not None
            and (type(model["version"]) is not int or model["version"] < 1)
        ):
            raise ValueError("Training manifest has an invalid model version.")
        task = prediction.get("task")
        target_values = prediction.get("target_values")
        if not isinstance(target_values, dict):
            raise TypeError("Training manifest has invalid target values.")
        strategy = prediction.get("class_selection_strategy")
        threshold = prediction.get("threshold")
        if task == "regression":
            if (
                set(prediction) != {"task", "target_column", "target_values"}
                or set(target_values) != {"kind", "schema"}
                or target_values["kind"] != "continuous"
                or not isinstance(target_values["schema"], dict)
                or target_values["schema"].get("type") != "number"
            ):
                raise ValueError("Regression manifest has invalid prediction metadata.")
        elif task == "classification":
            if (
                set(prediction)
                != {
                    "task",
                    "target_column",
                    "target_values",
                    "class_selection_strategy",
                    "threshold",
                }
                or set(target_values) != {"kind", "classes"}
                or target_values["kind"] != "classes"
            ):
                raise ValueError(
                    "Training manifest has invalid classification metadata."
                )
            classes = target_values["classes"]
            if (
                not isinstance(classes, list)
                or len(classes) < 2
                or any(type(value) is not int or value < 0 for value in classes)
                or len(set(classes)) != len(classes)
                or (len(classes) == 2 and classes != [0, 1])
            ):
                raise ValueError("Training manifest has invalid target classes.")
            if len(classes) == 2:
                if strategy != "max_f1" or (
                    type(threshold) not in (int, float)
                    or not math.isfinite(threshold)
                    or not 0 <= threshold <= 1
                ):
                    raise ValueError("Training manifest has invalid binary metadata.")
            elif strategy != "argmax" or threshold is not None:
                raise ValueError("Training manifest has invalid multiclass metadata.")
        else:
            raise ValueError("Training manifest has an invalid task.")
        return cls(
            run=ManifestRun(run_id=payload["run_id"]),
            model=ManifestModel(
                use_case=payload["use_case"],
                model_name=model["name"],
                model_version=model["version"],
                model_reference=LoggedModelReference(
                    model_uri=model["uri"], model_uuid=model["id"]
                ),
            ),
            training=ManifestTraining(
                task=task,
                target_column=prediction["target_column"],
                target_values=target_values,
                class_selection_strategy=strategy,
                threshold=threshold,
            ),
        )


@dataclass(frozen=True)
class ManifestForecast:
    """Serializable snapshot of a fitted forecasting contract."""

    task: Literal["forecasting"]
    series_column: str
    time_column: str
    target_column: str
    frequency: str
    horizon: int
    min_history: int
    series_ids: tuple[str, ...]
    cutoff: str
    dynamic_features: tuple[str, ...] = ()
    target_type: ForecastTargetType = "continuous"
    fourier: tuple[FourierSpec, ...] = ()

    @classmethod
    def from_use_case(
        cls,
        use_case: ForecastingUseCase,
        *,
        min_history: int,
        series_ids: tuple[str, ...],
        cutoff: str,
        features: ForecastFeatures | None = None,
    ) -> ManifestForecast:
        """Snapshot a forecasting use case and its fitted feature configuration.

        Args:
            use_case: Forecasting contract.
            min_history: Minimum number of observations required for prediction.
            series_ids: Series included in the fitted model.
            cutoff: Training cutoff timestamp.
            features: Fitted feature configuration, or defaults if omitted.

        Returns:
            Validated forecasting contract snapshot.

        Raises:
            ValueError: If Fourier feature names collide with input columns or
                the resulting snapshot is invalid.
        """
        if features is None:
            features = ForecastFeatures()
        if set(features.fourier_feature_columns).intersection(
            (
                use_case.series_column,
                use_case.time_column,
                use_case.target_column,
                *use_case.dynamic_feature_columns,
            )
        ):
            raise ValueError("Fourier feature names collide with input columns.")
        snapshot = cls(
            task="forecasting",
            series_column=use_case.series_column,
            time_column=use_case.time_column,
            target_column=use_case.target_column,
            frequency=use_case.frequency,
            horizon=use_case.horizon,
            min_history=min_history,
            series_ids=series_ids,
            cutoff=cutoff,
            dynamic_features=use_case.dynamic_feature_columns,
            target_type=use_case.target_type,
            fourier=tuple(features.fourier),
        )
        return cls._from_dict(snapshot.to_dict(), use_case_name=use_case.name)

    def to_dict(self) -> dict[str, Any]:
        """Return the snapshot with JSON-compatible sequences."""
        if not isinstance(self.series_ids, tuple):
            raise TypeError("Forecast manifest sequences must be tuples.")
        result = {
            "task": self.task,
            "series_column": self.series_column,
            "time_column": self.time_column,
            "target_column": self.target_column,
            "frequency": self.frequency,
            "horizon": self.horizon,
            "min_history": self.min_history,
            "series_ids": list(self.series_ids),
            "cutoff": self.cutoff,
            "target_type": self.target_type,
        }
        if self.dynamic_features:
            result["dynamic_features"] = list(self.dynamic_features)
        if self.fourier:
            result["fourier"] = [
                {"season_length": spec.season_length, "k": spec.k}
                for spec in self.fourier
            ]
        return result

    @classmethod
    def _from_dict(
        cls, prediction: dict[str, Any], *, use_case_name: str
    ) -> ManifestForecast:
        """Validate and construct a forecasting prediction contract.

        Args:
            prediction: Decoded prediction metadata.
            use_case_name: Use-case name for validating the contract.

        Returns:
            Validated forecasting contract snapshot.

        Raises:
            TypeError: If fields have invalid types.
            ValueError: If required fields or prediction metadata are invalid.
        """
        required = {
            "task",
            "series_column",
            "time_column",
            "target_column",
            "frequency",
            "horizon",
            "min_history",
            "series_ids",
            "cutoff",
            "target_type",
        }
        if not required <= set(prediction) or set(prediction) - required - {
            "dynamic_features",
            "fourier",
        }:
            raise ValueError("Forecast manifest has invalid prediction fields.")
        if prediction["task"] != "forecasting":
            raise ValueError("Forecast manifest has an invalid task.")
        if "dynamic_features" in prediction and not isinstance(
            prediction["dynamic_features"], list
        ):
            raise TypeError("Forecast manifest dynamic features must be a list.")
        dynamic_features = prediction.get("dynamic_features", [])
        if (
            any(
                not isinstance(name, str) or not name.strip()
                for name in dynamic_features
            )
            or len(set(dynamic_features)) != len(dynamic_features)
            or set(dynamic_features).intersection(
                {
                    prediction["series_column"],
                    prediction["time_column"],
                    prediction["target_column"],
                }
            )
        ):
            raise ValueError("Forecast manifest has invalid dynamic features.")
        frequency = prediction["frequency"]
        if not isinstance(frequency, str):
            raise TypeError("Forecast manifest frequency must be a string.")
        fourier_data = prediction.get("fourier", [])
        if not isinstance(fourier_data, list) or any(
            not isinstance(spec, dict) or set(spec) != {"season_length", "k"}
            for spec in fourier_data
        ):
            raise ValueError("Forecast manifest has invalid Fourier specifications.")
        fourier = tuple(FourierSpec(**spec) for spec in fourier_data)
        features = ForecastFeatures(fourier=list(fourier))
        use_case = ForecastingUseCase(
            name=use_case_name,
            description=None,
            series_column=prediction["series_column"],
            time_column=prediction["time_column"],
            target_column=prediction["target_column"],
            horizon=prediction["horizon"],
            frequency=frequency,
            target_type=prediction["target_type"],
        )
        if set(features.fourier_feature_columns).intersection(
            (
                prediction["series_column"],
                prediction["time_column"],
                prediction["target_column"],
                *dynamic_features,
            )
        ):
            raise ValueError("Forecast manifest Fourier features collide with inputs.")
        min_history = prediction["min_history"]
        if type(min_history) is not int or min_history < 1:
            raise ValueError(
                "Forecast manifest min_history must be a positive integer."
            )
        series_ids = prediction["series_ids"]
        if (
            not isinstance(series_ids, list)
            or not series_ids
            or any(
                not isinstance(value, str) or not value.strip() for value in series_ids
            )
            or len(set(series_ids)) != len(series_ids)
        ):
            raise ValueError("Forecast manifest has invalid series IDs.")
        cutoff = prediction["cutoff"]
        if not isinstance(cutoff, str):
            raise TypeError("Forecast manifest has an invalid cutoff.")
        try:
            timestamp = datetime.fromisoformat(cutoff)
        except ValueError as exc:
            raise ValueError("Forecast manifest has an invalid cutoff.") from exc
        if timestamp.tzinfo is not None:
            raise ValueError("Forecast manifest cutoff must be timezone-naive.")
        return cls(
            task="forecasting",
            series_column=use_case.series_column,
            time_column=use_case.time_column,
            target_column=use_case.target_column,
            frequency=use_case.frequency,
            horizon=use_case.horizon,
            min_history=min_history,
            series_ids=tuple(series_ids),
            cutoff=cutoff,
            dynamic_features=tuple(dynamic_features),
            target_type=use_case.target_type,
            fourier=tuple(features.fourier),
        )


@dataclass(frozen=True)
class ForecastingManifest:
    """Select an exact forecast model and its prediction contract."""

    run: ManifestRun
    model: ManifestModel
    training: ManifestForecast

    def to_dict(self) -> dict[str, Any]:
        """Return the manifest as a validated JSON-compatible dictionary."""
        payload = {
            "run_id": self.run.run_id,
            "use_case": self.model.use_case,
            "model": {
                "name": self.model.model_name,
                "version": self.model.model_version,
                "uri": self.model.model_reference.model_uri,
                "id": self.model.model_reference.model_uuid,
            },
            "prediction": self.training.to_dict(),
        }
        self._from_dict(payload)
        return payload

    def serialize(self) -> str:
        """Serialize validated manifest contents as formatted JSON."""
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    def write(self, path: Path) -> None:
        """Write the manifest to a JSON file.

        Args:
            path: Destination file; parent directories are created as needed.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.serialize(), encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> ForecastingManifest:
        """Read and validate a manifest from JSON.

        Args:
            path: JSON manifest file.

        Returns:
            Validated forecasting manifest.
        """
        return cls._from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def _from_dict(cls, payload: Any) -> ForecastingManifest:
        """Validate a decoded forecasting manifest and construct its contract.

        Args:
            payload: Decoded JSON value.

        Returns:
            Validated forecasting manifest.

        Raises:
            TypeError: If required objects have invalid types.
            ValueError: If identity or prediction metadata is invalid.
        """
        if not isinstance(payload, dict):
            raise TypeError("Forecast manifest must be a JSON object.")
        model = payload.get("model")
        prediction = payload.get("prediction")
        if not isinstance(model, dict) or not isinstance(prediction, dict):
            raise TypeError("Forecast manifest requires model and prediction objects.")
        for value in (
            payload.get("run_id"),
            payload.get("use_case"),
            model.get("name"),
            model.get("uri"),
            model.get("id"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Forecast manifest has a missing or invalid identity.")
        if model["uri"] != f"models:/{model['id']}":
            raise ValueError("Forecast manifest has an incompatible identity.")
        if "version" not in model or (
            model["version"] is not None
            and (type(model["version"]) is not int or model["version"] < 1)
        ):
            raise ValueError("Forecast manifest has an invalid model version.")
        return cls(
            run=ManifestRun(run_id=payload["run_id"]),
            model=ManifestModel(
                use_case=payload["use_case"],
                model_name=model["name"],
                model_version=model["version"],
                model_reference=LoggedModelReference(
                    model_uri=model["uri"],
                    model_uuid=model["id"],
                ),
            ),
            training=ManifestForecast._from_dict(
                prediction, use_case_name=payload["use_case"]
            ),
        )
