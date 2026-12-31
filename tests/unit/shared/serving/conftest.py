"""Fixtures shared by serving tests."""

from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from mlkit.serving.model_loader import ModelMetadata
from mlkit.serving.predictor import PredictionResult
from mlkit.serving.schemas import (
    PredictionErrorEvent,
    PredictionEvent,
)

SAMPLE_TIMESTAMP = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def sample_metadata() -> ModelMetadata:
    return ModelMetadata(
        model_name="churn-risk",
        model_alias="champion",
        model_version=5,
        model_threshold=0.5,
    )


@pytest.fixture
def sample_prediction_result(sample_metadata) -> PredictionResult:
    return PredictionResult(
        predicted_value=1,
        predicted_probabilities={"0": 0.13, "1": 0.87},
        timestamp=SAMPLE_TIMESTAMP,
        metadata=sample_metadata,
    )


@pytest.fixture
def sample_prediction_event() -> PredictionEvent:
    return PredictionEvent(
        request_id="req-1",
        timestamp=SAMPLE_TIMESTAMP,
        latency_ms=10.0,
        features=None,
        model_name="model",
        model_alias="champion",
        model_version=1,
        predicted_value=1,
        predicted_probabilities={"0": 0.1, "1": 0.9},
        threshold=0.5,
    )


@pytest.fixture
def sample_prediction_error_event() -> PredictionErrorEvent:
    exc = ValueError("invalid input")

    return PredictionErrorEvent(
        request_id="req-1",
        timestamp=SAMPLE_TIMESTAMP,
        latency_ms=10.0,
        model_name="model",
        model_alias="champion",
        model_version=1,
        error_type=type(exc).__name__,
        error_message=exc.args[0],
        traceback="sample traceback",
    )


@pytest.fixture
def prediction_event_factory() -> Callable[..., PredictionEvent]:
    def factory(**kwargs) -> PredictionEvent:
        return PredictionEvent(
            request_id=kwargs.get("request_id", "req-1"),
            timestamp=kwargs.get("timestamp", SAMPLE_TIMESTAMP),
            latency_ms=kwargs.get("latency_ms", 10.0),
            features=kwargs.get("features"),
            model_name=kwargs.get("model_name", "model"),
            model_alias=kwargs.get("model_alias", "champion"),
            model_version=kwargs.get("model_version", 1),
            predicted_value=kwargs.get("predicted_value", 1),
            predicted_probabilities=kwargs.get(
                "predicted_probabilities", {"0": 0.1, "1": 0.9}
            ),
            threshold=kwargs.get("threshold", 0.5),
        )

    return factory
