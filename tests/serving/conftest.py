"""Fixtures shared by serving tests."""

from collections.abc import Callable, Generator
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from mlkit.serving import api
from mlkit.serving.model_loader import LoadedModel, ModelMetadata
from mlkit.serving.predictor import PredictionResult
from mlkit.serving.schemas import (
    PredictionErrorEvent,
    PredictionEvent,
)
from mlkit.use_cases import UseCase


@pytest.fixture
def client(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    mock_model_factory: Callable[..., LoadedModel],
) -> Generator[Any, Any, Any]:
    monkeypatch.setattr(api, "load_model", lambda **_: mock_model_factory())
    with TestClient(api.create_app(use_case=binary_use_case)) as test_client:
        yield test_client


@pytest.fixture
def sample_input(
    binary_use_case: UseCase,
) -> BaseModel:
    return binary_use_case.feature_schema(
        age=45,
        tenure=24,
        usage_frequency=12,
        support_calls=1,
        payment_delay=0,
        last_interaction=5,
        total_spend=800.0,
        gender="Female",
        subscription_type="Premium",
        contract_length="Annual",
    )


@pytest.fixture
def sample_dict(sample_input: BaseModel) -> dict[str, Any]:
    return sample_input.model_dump()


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
        timestamp=datetime.now(UTC),
        metadata=sample_metadata,
    )


@pytest.fixture
def mock_model_factory(
    binary_use_case: UseCase,
) -> Callable[..., LoadedModel]:
    def factory(proba: float = 0.5, threshold: float = 0.5) -> LoadedModel:
        class MockModel:
            classes_ = np.array([0, 1])

            def predict_proba(self, X):
                return np.array([[1 - proba, proba]])

        metadata = ModelMetadata(
            model_name="churn-risk",
            model_alias="champion",
            model_version=5,
            model_threshold=threshold,
        )

        return LoadedModel(
            model=MockModel(),
            metadata=metadata,
            use_case=binary_use_case,
        )

    return factory


@pytest.fixture
def sample_prediction_event() -> PredictionEvent:
    return PredictionEvent(
        request_id="req-1",
        timestamp=datetime.now(UTC),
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
        timestamp=datetime.now(UTC),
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
            timestamp=kwargs.get("timestamp", datetime.now(UTC)),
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
