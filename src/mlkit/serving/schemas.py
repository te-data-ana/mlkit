"""Define request and response schemas for model inference events."""

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, create_model

from mlkit.use_cases import UseCase

Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
FinitePrediction = Annotated[float, Field(allow_inf_nan=False)]


def prediction_response_schema(use_case: UseCase) -> type[BaseModel]:
    """Create the API response schema for a use case's timestamp field.

    Args:
        use_case: Task, timestamp and target contract.

    Returns:
        Response schema class.
    """
    prediction_fields = (
        {
            "predicted_value": (
                Literal.__getitem__(use_case.target_values.classes),
                ...,
            ),
            "predicted_probabilities": (dict[str, Probability], ...),
        }
        if use_case.task == "classification"
        else {
            "predicted_value": (FinitePrediction, ...),
        }
    )
    return create_model(
        f"PredictionResponse_{use_case.event_time_column}",
        **{
            use_case.event_time_column: (datetime, ...),
            **prediction_fields,
            "metadata": (dict[str, Any], ...),
        },
    )


class BaseInferenceEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    timestamp: datetime
    latency_ms: float = Field(ge=0)

    model_name: str
    model_alias: str | None
    model_version: int

    # Optional feature logging
    features: dict[str, Any] | None = None


class PredictionEvent(BaseInferenceEvent):
    """Prediction event with optional classification probabilities."""

    event: Literal["prediction"] = "prediction"
    predicted_value: (
        StrictInt | Annotated[float, Field(strict=True, allow_inf_nan=False)]
    )
    predicted_probabilities: dict[str, Probability] | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class PredictionErrorEvent(BaseInferenceEvent):
    event: Literal["prediction_error"] = "prediction_error"

    error_type: str
    error_message: str
    traceback: str
