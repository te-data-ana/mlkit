"""Versioned contract for selecting and scoring an exact trained model."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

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


@dataclass(frozen=True)
class ManifestTraining:
    """Prediction contract for the trained model."""

    target_classes: tuple[int, ...]
    class_selection_strategy: str
    threshold: float | None


@dataclass(frozen=True)
class TrainingManifest:
    """Select an exact model and its class prediction contract."""

    run: ManifestRun
    model: ManifestModel
    training: ManifestTraining

    def to_dict(self) -> dict[str, Any]:
        """Return the manifest as a JSON-compatible dictionary."""
        return {
            "run_id": self.run.run_id,
            "use_case": self.model.use_case,
            "model": {
                "name": self.model.model_name,
                "version": self.model.model_version,
                "uri": self.model.model_reference.model_uri,
                "id": self.model.model_reference.model_uuid,
            },
            "prediction": {
                "target_classes": list(self.training.target_classes),
                "class_selection_strategy": self.training.class_selection_strategy,
                "threshold": self.training.threshold,
            },
        }

    def serialize(self) -> str:
        """Serialize validated manifest contents as formatted JSON."""
        payload = self.to_dict()
        self._from_dict(payload)
        return json.dumps(payload, indent=2, allow_nan=False) + "\n"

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
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Training manifest has a missing or invalid identity.")
        if "version" not in model or (
            model["version"] is not None
            and (type(model["version"]) is not int or model["version"] < 1)
        ):
            raise ValueError("Training manifest has an invalid model version.")
        classes = prediction.get("target_classes")
        if (
            not isinstance(classes, list)
            or len(classes) < 2
            or any(type(value) is not int for value in classes)
            or len(set(classes)) != len(classes)
        ):
            raise ValueError("Training manifest has invalid target classes.")
        strategy = prediction.get("class_selection_strategy")
        threshold = prediction.get("threshold")
        if "threshold" not in prediction:
            raise ValueError("Training manifest is missing the prediction threshold.")
        if len(classes) == 2:
            if strategy != "max_f1" or (
                type(threshold) not in (int, float)
                or not math.isfinite(threshold)
                or not 0 <= threshold <= 1
            ):
                raise ValueError(
                    "Training manifest has invalid binary prediction metadata."
                )
        elif strategy != "argmax" or threshold is not None:
            raise ValueError(
                "Training manifest has invalid multiclass prediction metadata."
            )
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
                target_classes=tuple(classes),
                class_selection_strategy=strategy,
                threshold=threshold,
            ),
        )
