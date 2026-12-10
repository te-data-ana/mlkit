import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import Field, ValidationError
from sklearn.dummy import DummyRegressor

from mlkit.data import validate_data
from mlkit.serving import api, model_loader
from mlkit.serving.model_loader import LoadedModel, ModelMetadata, load_model
from mlkit.serving.prediction_logger import PredictionLogger
from mlkit.use_cases import ContinuousTargetValues, UseCase


@pytest.fixture
def temp_prediction_logger(binary_use_case: UseCase, tmp_path: Path):
    return PredictionLogger(
        prediction_log_path=tmp_path / "predictions.jsonl",
        error_log_path=tmp_path / "prediction_errors.jsonl",
        log_features=True,
        use_case=binary_use_case,
    )


@pytest.fixture(autouse=True)
def patch_prediction_logger(
    monkeypatch: pytest.MonkeyPatch,
    temp_prediction_logger: PredictionLogger,
) -> None:
    monkeypatch.setattr(
        api,
        "PredictionLogger",
        lambda **kwargs: temp_prediction_logger,
    )


@pytest.mark.unit
def test_health_endpoint_preserves_and_generates_request_ids(
    client: TestClient,
) -> None:
    response = client.get(
        "/health",
        headers={"X-Request-ID": "test-request-id"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.headers["X-Request-ID"] == "test-request-id"
    response = client.get("/health")

    assert "X-Request-ID" in response.headers
    assert response.headers["X-Request-ID"]


@pytest.mark.unit
def test_ready_endpoint_returns_ready_status(client: TestClient) -> None:
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


@pytest.mark.integration
def test_predict_endpoint_returns_prediction_payload(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    sample_dict: dict[str, Any],
) -> None:
    logged = {}

    def fake_log_prediction(**kwargs):
        logged.update(kwargs)

    monkeypatch.setattr(
        client.app.state.prediction_logger,
        "log_prediction",
        fake_log_prediction,
    )

    response = client.post("/predict", json=sample_dict)

    assert response.status_code == 200
    assert logged["request_id"]

    payload = response.json()

    assert "predicted_value" in payload
    assert set(payload["predicted_probabilities"]) == {"0", "1"}
    assert "metadata" in payload
    assert payload["predicted_value"] in {0, 1}
    assert 0 <= payload["predicted_probabilities"]["1"] <= 1


@pytest.mark.integration
@pytest.mark.parametrize("predicted_value", [30.0, 0.0])
def test_regression_api_and_prediction_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
    predicted_value: float,
) -> None:
    frame = regression_data_factory(2).drop(columns="target")
    model = DummyRegressor().fit(frame, [predicted_value, predicted_value])
    loaded = LoadedModel(
        model=model,
        metadata=ModelMetadata("regression-model", None, 1, None),
        use_case=regression_use_case,
    )
    monkeypatch.setattr(api, "load_model", lambda **_: loaded)
    monkeypatch.setattr(api, "PredictionLogger", PredictionLogger)
    monkeypatch.delenv("MODEL_MANIFEST", raising=False)
    monkeypatch.setenv("LOGGING_DIR", str(tmp_path))
    monkeypatch.setenv("LOG_FEATURES", "true")
    with TestClient(api.create_app(regression_use_case)) as client:
        response = client.post("/predict", json=frame.iloc[0].to_dict())
    assert response.status_code == 200
    assert response.json()["predicted_value"] == predicted_value
    assert "predicted_class" not in response.json()
    assert "predicted_probabilities" not in response.json()
    event = json.loads((tmp_path / "predictions.jsonl").read_text())
    assert event["predicted_value"] == predicted_value
    assert "predicted_probabilities" not in event


@pytest.mark.integration
def test_regression_api_allows_finite_predictions_outside_observed_target_domain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    use_case = replace(
        regression_use_case,
        target_values=ContinuousTargetValues(
            Annotated[float, Field(ge=0, multiple_of=1, allow_inf_nan=False)]
        ),
    )
    frame = regression_data_factory(2).drop(columns="target")
    model = DummyRegressor().fit(frame, [-0.5, -0.5])
    loaded = LoadedModel(
        model, ModelMetadata("regression-model", None, 1, None), use_case
    )
    monkeypatch.setattr(api, "load_model", lambda **_: loaded)
    monkeypatch.setattr(api, "PredictionLogger", PredictionLogger)
    monkeypatch.delenv("MODEL_MANIFEST", raising=False)
    monkeypatch.setenv("LOGGING_DIR", str(tmp_path))
    with TestClient(api.create_app(use_case)) as client:
        response = client.post("/predict", json=frame.iloc[0].to_dict())
    assert response.status_code == 200
    assert response.json()["predicted_value"] == -0.5


@pytest.mark.unit
def test_predict_logs_error_when_prediction_fails(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    sample_dict: dict[str, Any],
) -> None:
    class FailingPredictor:
        def predict(self, *args, **kwargs):
            raise RuntimeError("prediction failed")

    calls = {}

    def log_error(**kwargs):
        calls.update(kwargs)

    client.app.state.predictor = FailingPredictor()
    monkeypatch.setattr(
        client.app.state.prediction_logger,
        "log_error",
        log_error,
    )

    with pytest.raises(RuntimeError, match="prediction failed"):
        client.post("/predict", json=sample_dict)

    assert calls["request_id"]
    assert calls["latency_ms"] >= 0
    assert isinstance(calls["exception"], RuntimeError)


@pytest.mark.unit
def test_predict_handles_log_error_failure(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sample_dict: dict[str, Any],
) -> None:
    class FailingPredictor:
        def predict(self, *args, **kwargs):
            raise RuntimeError("prediction failed")

    def failing_log_error(**kwargs):
        raise RuntimeError("cannot write log")

    client.app.state.predictor = FailingPredictor()

    monkeypatch.setattr(
        client.app.state.prediction_logger,
        "log_error",
        failing_log_error,
    )

    with pytest.raises(RuntimeError, match="prediction failed"):
        client.post("/predict", json=sample_dict)

    assert "Failed to persist prediction error event." in caplog.text


@pytest.mark.integration
def test_predictor_loads_once_per_api_lifetime(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    mock_model_factory: Callable[..., LoadedModel],
    sample_dict: dict[str, Any],
) -> None:
    load_count = 0
    loaded_use_cases: list[UseCase] = []
    loaded_settings: list[object] = []

    settings_factory = Mock(wraps=api.ServingSettings)

    def load_once(
        *, use_case: UseCase, manifest: object | None, settings: object
    ) -> LoadedModel:
        nonlocal load_count
        load_count += 1
        loaded_use_cases.append(use_case)
        loaded_settings.append(settings)
        return mock_model_factory()

    monkeypatch.setattr(api, "load_model", load_once)
    monkeypatch.setattr(api, "ServingSettings", settings_factory)

    with TestClient(api.create_app(binary_use_case)) as test_client:
        first_response = test_client.post("/predict", json=sample_dict)
        second_response = test_client.post("/predict", json=sample_dict)

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert load_count == 1
    settings_factory.assert_called_once_with()
    assert loaded_use_cases == [binary_use_case]
    assert loaded_settings == [test_client.app.state.settings]


@pytest.mark.unit
def test_api_loads_model_from_manifest_at_startup(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    mock_model_factory: Callable[..., LoadedModel],
    tmp_path: Path,
) -> None:
    manifest = object()
    settings = SimpleNamespace(
        model_manifest=tmp_path / "manifest.json",
        model_version=None,
        prediction_log_path=tmp_path / "predictions.jsonl",
        error_log_path=tmp_path / "errors.jsonl",
        log_features=True,
        request_id_header="X-Request-ID",
    )
    load = Mock(return_value=mock_model_factory())
    monkeypatch.setattr(api, "ServingSettings", lambda: settings)
    monkeypatch.setattr(
        api.TrainingManifest,
        "read",
        Mock(return_value=manifest),
    )
    monkeypatch.setattr(api, "load_model", load)

    with TestClient(api.create_app(binary_use_case)) as test_client:
        ready_response = test_client.get("/ready")

    assert ready_response.status_code == 200
    load.assert_called_once_with(
        use_case=binary_use_case, manifest=manifest, settings=settings
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("model_version", "expected_alias"),
    [(None, "champion"), (9, None)],
)
def test_api_loads_configured_model_selector(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    mock_model_factory: Callable[..., LoadedModel],
    tmp_path: Path,
    model_version: int | None,
    expected_alias: str | None,
) -> None:
    settings = api.ServingSettings(
        model_name="churn-risk",
        model_alias="champion",
        model_version=model_version,
        model_manifest=None,
        logging_dir=tmp_path,
    )
    registry = Mock()
    registry.load_registered_model.return_value = SimpleNamespace(
        model=mock_model_factory().model,
        model_version=SimpleNamespace(version="9"),
        model_threshold=0.5,
    )
    monkeypatch.setattr(api, "ServingSettings", lambda: settings)
    monkeypatch.setattr(model_loader, "ModelRegistry", lambda: registry)
    monkeypatch.setattr(model_loader.mlflow, "set_tracking_uri", Mock())

    with TestClient(api.create_app(binary_use_case)) as test_client:
        assert test_client.get("/ready").status_code == 200

    registry.load_registered_model.assert_called_once_with(
        model_name="churn-risk",
        expected_use_case=binary_use_case,
        model_alias=expected_alias,
        model_version=model_version,
    )


@pytest.mark.unit
def test_api_reports_not_ready_when_model_loading_fails(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    sample_dict: dict[str, Any],
) -> None:
    def fail_to_load(**kwargs: object) -> None:
        raise RuntimeError("model alias is unavailable")

    monkeypatch.setattr(api, "load_model", fail_to_load)

    with TestClient(api.create_app(binary_use_case)) as test_client:
        health_response = test_client.get("/health")
        ready_response = test_client.get("/ready")
        predict_response = test_client.post("/predict", json=sample_dict)

    assert health_response.status_code == 200
    assert ready_response.status_code == 503
    assert ready_response.json() == {"status": "not_ready"}
    assert predict_response.status_code == 503


@pytest.mark.unit
def test_predict_endpoint_rejects_invalid_features(client: TestClient) -> None:
    response = client.post("/predict", json={"age": 45, "gender": "XY"})

    assert response.status_code == 422


@pytest.mark.integration
@pytest.mark.parametrize(
    ("field", "value", "valid"),
    [
        ("age", 18, True),
        ("age", "115", True),
        ("age", 17, False),
        ("age", 18.5, False),
        ("tenure", -1, False),
        ("gender", "invalid", False),
        ("total_spend", None, False),
    ],
)
def test_dataframe_and_api_share_feature_validation(
    binary_use_case: UseCase,
    client: TestClient,
    sample_dict: dict[str, Any],
    field: str,
    value: Any,
    valid: bool,
) -> None:
    payload = sample_dict | {field: value}
    response = client.post("/predict", json=payload)
    assert response.status_code == (200 if valid else 422)
    if valid:
        result = validate_data(df=pd.DataFrame([payload]), use_case=binary_use_case)
        assert (
            result.iloc[0][field]
            == binary_use_case.feature_schema(**payload).model_dump()[field]
        )
    else:
        with pytest.raises(ValidationError):
            validate_data(pd.DataFrame([payload]), binary_use_case)


@pytest.mark.integration
def test_api_serves_predictions_from_registered_model(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    registered_model: dict[str, object],
    sample_dict: dict[str, Any],
) -> None:
    def load_registered_model(
        *, use_case: UseCase, manifest: object | None, settings: object
    ) -> LoadedModel:
        return load_model(
            use_case=use_case,
            tracking_uri=str(registered_model["tracking_uri"]),
            model_name=str(registered_model["model_name"]),
            model_alias=str(registered_model["model_alias"]),
        )

    monkeypatch.setattr(api, "load_model", load_registered_model)

    with TestClient(api.create_app(binary_use_case)) as test_client:
        health_response = test_client.get("/health")
        ready_response = test_client.get("/ready")
        predict_response = test_client.post("/predict", json=sample_dict)

    assert health_response.status_code == 200
    assert ready_response.status_code == 200
    assert predict_response.status_code == 200
    assert 0 <= predict_response.json()["predicted_probabilities"]["1"] <= 1
