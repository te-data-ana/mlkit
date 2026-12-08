"""Versioned contract for selecting and scoring an exact trained model."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import TypeAdapter

from mlkit.use_cases import ClassTargetValues, ContinuousTargetValues, UseCase

if TYPE_CHECKING:
    from mlflow.models.model import ModelInfo


@dataclass(frozen=True)
class LoggedModelReference:
    """Identity and URI of an MLflow logged model."""

    model_uri: str
    model_uuid: str

    @classmethod
    def from_model_info(cls, model_info: ModelInfo) -> LoggedModelReference:
        """Create a reference from the logged model metadata."""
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
    """Return a JSON-compatible snapshot of the use-case target values."""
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
        """Snapshot a use-case contract and the trained decision threshold."""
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
        """Write the manifest to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.serialize(), encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> TrainingManifest:
        """Read and validate a manifest from JSON."""
        return cls._from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def _from_dict(cls, payload: Any) -> TrainingManifest:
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
