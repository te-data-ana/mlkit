"""Run validated inference and produce structured prediction results."""

import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from mlkit.classification.probabilities import validate_and_align_probabilities
from mlkit.classification.threshold import classify_probabilities
from mlkit.serving.model_loader import LoadedModel, ModelMetadata

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    timestamp: datetime
    predicted_value: int | float
    metadata: ModelMetadata
    predicted_probabilities: dict[str, float] | None = None

    def to_response(self, time_column: str) -> dict[str, Any]:
        """Serialize the result using the selected use case's timestamp name.

        Args:
            time_column: Key to use for the prediction timestamp.

        Returns:
            Response fields including the timestamp, prediction, metadata, and
            probabilities when available.
        """
        response = {
            time_column: self.timestamp,
            "predicted_value": self.predicted_value,
            "metadata": asdict(self.metadata),
        }
        if self.predicted_probabilities is not None:
            response["predicted_probabilities"] = self.predicted_probabilities
        return response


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
            self.use_case.task == "regression"
            and self.metadata.model_threshold is not None
        ):
            raise ValueError("Regression prediction must not use a class threshold.")
        if (
            self.use_case.task == "classification"
            and len(self.use_case.class_labels) > 2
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
            if self.use_case.task == "regression":
                predicted_value = float(self._values(df)[0])
                predicted_probabilities = None
            elif self.use_case.task == "classification":
                probabilities = self._probabilities(df)
                predicted_value = int(self._classes(probabilities)[0])
                predicted_probabilities = {
                    str(label): float(probabilities[0, index])
                    for index, label in enumerate(self.use_case.class_labels)
                }
            else:
                raise ValueError(f"Unknown task {self.use_case.task}.")

            return PredictionResult(
                timestamp=timestamp,
                predicted_value=predicted_value,
                metadata=self.metadata,
                predicted_probabilities=predicted_probabilities,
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
            result = df.copy()
            if self.use_case.task == "regression":
                result["predicted_value"] = self._values(df)
            else:
                probabilities = self._probabilities(df)
                result["predicted_value"] = self._classes(probabilities)
                for index, label in enumerate(self.use_case.class_labels):
                    result[f"predicted_probability_{label}"] = probabilities[:, index]
                if len(self.use_case.class_labels) == 2:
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

    def _values(self, df: pd.DataFrame) -> np.ndarray:
        """Predict and validate one finite regression value per row.

        Args:
            df: Feature rows.

        Returns:
            One-dimensional prediction array.

        Raises:
            ValueError: If predictions are nonfinite or have the wrong shape.
        """
        values = np.asarray(self.model.predict(df), dtype=float)
        if values.shape != (len(df),) or not np.isfinite(values).all():
            raise ValueError(
                "Regression predictions must be finite and match input rows."
            )
        return values

    def _probabilities(self, df: pd.DataFrame) -> np.ndarray:
        """Predict probabilities aligned to the use-case class order.

        Args:
            df: Feature rows.

        Returns:
            Probability matrix with one row per input.

        Raises:
            ValueError: If probabilities or their row count are invalid.
        """
        probabilities = validate_and_align_probabilities(
            probabilities=self.model.predict_proba(df),
            model_classes=self.model.classes_,
            target_classes=self.use_case.class_labels,
        )
        if len(probabilities) != len(df):
            raise ValueError("Model probability output must contain one row per input.")
        return probabilities

    def _classes(self, probabilities: np.ndarray) -> np.ndarray:
        return classify_probabilities(
            probabilities=probabilities,
            classes=self.use_case.class_labels,
            threshold=self.metadata.model_threshold,
        )

    @staticmethod
    def _timestamp() -> datetime:
        return datetime.now(UTC)
