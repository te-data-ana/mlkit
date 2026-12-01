import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from mlkit.evaluation import validate_and_align_probabilities
from mlkit.serving.model_loader import LoadedModel, ModelMetadata

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    timestamp: datetime
    predicted_class: int
    predicted_probabilities: dict[str, float]
    metadata: ModelMetadata

    def to_response(self, time_column: str) -> dict[str, Any]:
        """Serialize the result using the selected use case's timestamp name."""
        return {
            time_column: self.timestamp,
            "predicted_class": self.predicted_class,
            "predicted_probabilities": self.predicted_probabilities,
            "metadata": asdict(self.metadata),
        }


class Predictor:
    def __init__(self, loaded_model: LoadedModel) -> None:
        """Initialize a predictor from a loaded model and its metadata.

        Args:
            loaded_model: Model object and serving metadata returned by
                ``load_model``.
        """
        self.model = loaded_model.model
        self.metadata = loaded_model.metadata
        self.use_case = loaded_model.use_case
        if (
            len(self.use_case.target_classes) > 2
            and self.metadata.model_threshold is not None
        ):
            raise ValueError(
                "Multiclass prediction requires an argmax model without a threshold."
            )
        logger.info(
            "Initialized predictor for model version '%s' with threshold %s.",
            self.metadata.model_version,
            self.metadata.model_threshold,
        )

    def predict(
        self, features: BaseModel, timestamp: datetime | None = None
    ) -> PredictionResult:
        """Predict the target class for one validated set of use-case features.

        Args:
            features: Validated use-case feature values.
            timestamp: Optional timestamp for the provided features. If omitted,
                use the current UTC time.

        Returns:
            Prediction result containing all class probabilities, the predicted
            class, and model metadata.

        Raises:
            ValueError: If model probabilities are not a valid class-probability
                matrix or the binary decision threshold is missing.
        """
        if timestamp is None:
            timestamp = self._timestamp()

        try:
            df = pd.DataFrame([features.model_dump()])
            probabilities = self._probabilities(df)
            predicted_class = int(self._classes(probabilities)[0])
            class_probabilities = {
                str(label): float(probabilities[0, index])
                for index, label in enumerate(self.use_case.target_classes)
            }

            return PredictionResult(
                timestamp=timestamp,
                predicted_class=predicted_class,
                predicted_probabilities=class_probabilities,
                metadata=self.metadata,
            )
        except Exception:
            logger.exception("Single-record prediction failed.")
            raise

    def predict_batch(
        self, df: pd.DataFrame, *, add_prediction_timestamp: bool = False
    ) -> pd.DataFrame:
        """Predict classes and probabilities for multiple records.

        Args:
            df: DataFrame containing one data record per row.
            add_prediction_timestamp: Add one UTC prediction time if the
                use-case event-time column is absent. Existing times are preserved.

        Returns:
            DataFrame indexed like ``df`` with per-class probabilities,
            predicted classes, the binary threshold when applicable, and model version.

        Raises:
            ValueError: If model probabilities are not a valid class-probability
                matrix or the binary decision threshold is missing.
        """
        try:
            logger.info("Starting batch prediction for %d rows.", len(df))
            probabilities = self._probabilities(df)
            result = df.copy()
            for index, label in enumerate(self.use_case.target_classes):
                result[f"predicted_probability_{label}"] = probabilities[:, index]
            result["predicted_class"] = self._classes(probabilities)
            if len(self.use_case.target_classes) == 2:
                result["threshold"] = self.metadata.model_threshold
            result["model_version"] = self.metadata.model_version
            if (
                add_prediction_timestamp
                and self.use_case.event_time_column not in result
            ):
                result[self.use_case.event_time_column] = self._timestamp()

            logger.info(
                "Batch prediction completed for %d rows.",
                len(result),
            )
            return result
        except Exception:
            logger.exception("Batch prediction failed for %d rows.", len(df))
            raise

    def _probabilities(self, df: pd.DataFrame) -> np.ndarray:
        probabilities = validate_and_align_probabilities(
            probabilities=self.model.predict_proba(df),
            model_classes=self.model.classes_,
            target_classes=self.use_case.target_classes,
        )
        if len(probabilities) != len(df):
            raise ValueError("Model probability output must contain one row per input.")
        return probabilities

    def _classes(self, probabilities: np.ndarray) -> np.ndarray:
        if len(self.use_case.target_classes) == 2:
            if self.metadata.model_threshold is None:
                raise ValueError("Binary prediction requires a decision threshold.")
            return (probabilities[:, 1] >= self.metadata.model_threshold).astype(int)
        return np.asarray(self.use_case.target_classes)[probabilities.argmax(axis=1)]

    @staticmethod
    def _timestamp() -> datetime:
        return datetime.now(UTC)
