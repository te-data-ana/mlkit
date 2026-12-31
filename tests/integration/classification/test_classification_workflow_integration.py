import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlkit import batch_predict
from mlkit.config import RuntimeSettings
from mlkit.config.schemas import TrainingConfig
from mlkit.data.splitting import create_data_splits
from mlkit.monitoring import core
from mlkit.serving import api
from mlkit.serving.model_loader import LoadedModel, ModelMetadata
from mlkit.serving.predictor import Predictor
from mlkit.training import train_model
from mlkit.use_cases import UseCase
from tests.support.integration_cases import (
    USE_CASE_REUSE_ALTERNATE_USE_CASE as ALTERNATE_USE_CASE,
)
from tests.support.integration_cases import (
    use_case_reuse_alternate_df as _alternate_df,
)


@pytest.mark.integration
@pytest.mark.parametrize(("classes", "calibration"), [(3, "sigmoid"), (12, "none")])
@pytest.mark.filterwarnings(
    "ignore:'future.no_silent_downcasting' is deprecated",
    "ignore:The resulting number of chunks is too low.",
)
def test_synthetic_multiclass_training_api_and_monitoring(
    classes: int,
    calibration: str,
    multiclass_use_case_factory: Callable[[int], UseCase],
    multiclass_data_factory: Callable[..., pd.DataFrame],
    config_factory: Callable[..., TrainingConfig],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_case = multiclass_use_case_factory(classes)
    frame = multiclass_data_factory(classes * 60, classes)
    create_data_splits(
        use_case, frame, split_name="s", settings=RuntimeSettings(data_dir=tmp_path)
    )
    fit, validation, test, monitoring = [
        pd.read_parquet(tmp_path / f"splits/s_{part}.parquet")
        for part in ("fit", "validation", "test", "monitoring")
    ]
    for part in (fit, validation, test, monitoring):
        assert set(part["label"]) == set(range(classes))
    result = train_model(
        use_case=use_case,
        config=config_factory(model_alias="dt"),
        fit_df=fit,
        validation_df=validation,
        test_df=test,
        calibration_method=calibration,
    )
    assert result.threshold is None
    assert np.isfinite(result.metrics["roc_auc"])
    loaded = LoadedModel(
        result.trained_pipeline, ModelMetadata("synthetic", None, 1, None), use_case
    )
    reference = Predictor(loaded).predict_batch(test)
    assert all(f"predicted_probability_{c}" in reference for c in range(classes))
    assert "predicted_probability" not in reference and "threshold" not in reference

    settings = SimpleNamespace(
        model_manifest=None,
        model_version=None,
        model_name="synthetic",
        prediction_log_path=tmp_path / "predictions.jsonl",
        error_log_path=tmp_path / "errors.jsonl",
        log_features=True,
        request_id_header="X-Request-ID",
    )
    monkeypatch.setattr(api, "ServingSettings", lambda: settings)
    monkeypatch.setattr(api, "load_model", lambda **_: loaded)
    with TestClient(api.create_app(use_case)) as client:
        for record in monitoring.drop(columns="label").to_dict("records"):
            response = client.post(
                "/predict", json=record, params={"timestamp": "2026-11-01T00:00:00"}
            )
            assert response.status_code == 200
            assert set(response.json()["predicted_probabilities"]) == {
                str(c) for c in range(classes)
            }
            assert "predicted_probability" not in response.json()
    events = core._event_log_to_df(settings.prediction_log_path, "prediction", use_case)
    event = json.loads(settings.prediction_log_path.read_text().splitlines()[0])
    assert set(event["predicted_probabilities"]) == {str(c) for c in range(classes)}
    report = core.build_monitoring_report(
        reference, events, use_case=use_case, drift=True
    ).summary
    assert not report.empty
    assert f"predicted_class_{classes - 1}_rate" in report
    baseline = report.loc[report["period"] == "reference"]
    assert len(baseline) == 6
    assert baseline["cbpe_precision"].notna().all()
    assert baseline["univariate_drift_alert_count"].notna().all()


@pytest.mark.integration
def test_alternate_use_case_runs_training_batch_api_and_monitoring(
    config_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = config_factory(model_alias="dt")
    df = _alternate_df()
    result = train_model(
        use_case=ALTERNATE_USE_CASE,
        config=config,
        fit_df=df.iloc[:6],
        validation_df=df.iloc[6:8],
        test_df=df.iloc[8:],
    )
    assert result.feature_names_in == list(ALTERNATE_USE_CASE.feature_columns)
    loaded_model = LoadedModel(
        model=result.trained_pipeline,
        metadata=ModelMetadata(
            model_name="alternate-model",
            model_alias=None,
            model_version=1,
            model_threshold=result.threshold,
        ),
        use_case=ALTERNATE_USE_CASE,
    )
    monkeypatch.setattr(batch_predict, "load_model", lambda **_: loaded_model)

    scored = batch_predict.run_batch_prediction(
        df=df.drop(columns="label"),
        use_case=ALTERNATE_USE_CASE,
    )
    assert scored["predicted_probability_1"].between(0, 1).all()
    assert scored["record_id"].tolist() == df["record_id"].tolist()

    api_settings = SimpleNamespace(
        model_manifest=None,
        model_version=None,
        model_name="alternate-model",
        prediction_log_path=tmp_path / "predictions.jsonl",
        error_log_path=tmp_path / "errors.jsonl",
        log_features=True,
        request_id_header="X-Request-ID",
    )
    monkeypatch.setattr(api, "ServingSettings", lambda: api_settings)
    monkeypatch.setattr(api, "load_model", lambda **_: loaded_model)
    with TestClient(api.create_app(ALTERNATE_USE_CASE)) as client:
        valid = client.post(
            "/predict",
            json={"amount": 12, "category": "even"},
            params={"timestamp": "2026-01-11T00:00:00"},
        )
        invalid = client.post("/predict", json={"amount": "invalid"})

    assert valid.status_code == 200
    assert valid.json()["predicted_value"] in {0, 1}
    assert valid.json()["event_date"] == "2026-01-11T00:00:00"
    assert "reference_date" not in valid.json()
    openapi = client.get("/openapi.json").json()
    response_schema = openapi["components"]["schemas"]["PredictionResponse_event_date"]
    assert "event_date" in response_schema["properties"]
    assert "reference_date" not in response_schema["properties"]
    assert invalid.status_code == 422
    prediction_event = json.loads((tmp_path / "predictions.jsonl").read_text())
    assert prediction_event["event_date"] == "2026-01-11T00:00:00"
    assert "reference_date" not in prediction_event

    reference = _alternate_df(4).assign(
        predicted_probability_0=[0.9, 0.1, 0.8, 0.2],
        predicted_probability_1=[0.1, 0.9, 0.2, 0.8],
        predicted_value=[0, 1, 0, 1],
        model_version=1,
    )
    analysis = _alternate_df(4).assign(
        event_date=pd.date_range("2026-02-01", periods=4),
        predicted_probability_0=[0.9, 0.1, 0.8, 0.2],
        predicted_probability_1=[0.1, 0.9, 0.2, 0.8],
        predicted_value=[0, 1, 0, 1],
        model_version=1,
    )
    prepared = core._prepare_validated_df(
        df=reference.copy(),
        name="reference",
        source="batch",
        use_case=ALTERNATE_USE_CASE,
        require_target=True,
        require_features=True,
    )
    assert ALTERNATE_USE_CASE.time_column in prepared
    assert prepared[ALTERNATE_USE_CASE.target_column].nunique() == 2
    report = core.build_monitoring_report(
        reference=reference,
        analysis=analysis,
        use_case=ALTERNATE_USE_CASE,
        source_reference="batch",
        source_analysis="batch",
        drift=False,
    )
    assert not report.summary.empty
