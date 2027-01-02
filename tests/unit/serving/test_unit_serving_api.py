"""Test the model serving API."""

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from mlkit.serving import api
from mlkit.serving.model_loader import LoadedModel
from mlkit.use_cases import UseCase


def test_create_app_health_ready_and_predict(
    binary_use_case: UseCase,
    mock_model_factory: Callable[..., LoadedModel],
    sample_input: BaseModel,
    serving_environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = mock_model_factory(proba=0.8)
    monkeypatch.setattr(api, "load_model", lambda **kwargs: loaded)

    with TestClient(api.create_app(binary_use_case)) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        response = client.post(
            "/predict",
            json=sample_input.model_dump(),
            headers={"X-Request-ID": "request-123"},
        )

    assert health.status_code == 200
    assert health.json() == {"status": "healthy"}
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready"}
    assert response.status_code == 200
    assert response.json()["predicted_value"] == 1
    assert response.json()["predicted_probabilities"] == pytest.approx(
        {"0": 0.2, "1": 0.8}
    )
    assert response.headers["X-Request-ID"] == "request-123"


def test_create_app_returns_not_ready_when_model_load_fails(
    binary_use_case: UseCase,
    sample_input: BaseModel,
    serving_environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_load(**kwargs):
        del kwargs
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(api, "load_model", fail_load)

    with TestClient(api.create_app(binary_use_case)) as client:
        ready = client.get("/ready")
        predict = client.post("/predict", json=sample_input.model_dump())

    assert ready.status_code == 503
    assert ready.json() == {"status": "not_ready"}
    assert predict.status_code == 503


def test_create_app_from_environment_requires_use_case(
    serving_environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("USE_CASE", raising=False)
    with pytest.raises(ValueError, match="USE_CASE"):
        api.create_app_from_environment()
