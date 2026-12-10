"""Tests for garment productivity regression."""

import json
import shlex
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.tree import DecisionTreeRegressor
from use_cases.productivity import (
    PRODUCTIVITY_USE_CASE,
    ProductivityFeatureBuilder,
    ProductivityInputFeatures,
)

from mlkit.config import RuntimeSettings
from mlkit.data.ingestion import ingest_prediction_logs
from mlkit.data.splitting import create_split
from mlkit.data.uci import prepare_uci_snapshot
from mlkit.models.pipelines import build_model_pipeline
from mlkit.serving import api
from mlkit.serving.model_loader import LoadedModel, ModelMetadata
from mlkit.training.cross_validation import make_cv_splits
from mlkit.use_cases import get_use_case

pytestmark = pytest.mark.usecase


def _record() -> dict[str, str | float | int | None]:
    return {
        "department": "sweing",
        "day": "Thursday",
        "team": 1,
        "targeted_productivity": 0.8,
        "smv": 20.0,
        "wip": None,
        "over_time": 120,
        "incentive": 10,
        "idle_time": 0.5,
        "idle_men": 2,
        "no_of_style_change": 0,
        "no_of_workers": 45.5,
    }


@pytest.mark.unit
def test_productivity_schema_retains_fractional_and_missing_values() -> None:
    record = ProductivityInputFeatures.model_validate(_record())
    assert record.no_of_workers == 45.5
    assert record.idle_time == 0.5
    assert record.wip is None
    for field, value in (("team", 1.5), ("wip", -1), ("smv", float("inf"))):
        with pytest.raises(ValidationError):
            ProductivityInputFeatures.model_validate(_record() | {field: value})
    frame = pd.DataFrame([_record() | {"actual_productivity": 1.12}])
    assert PRODUCTIVITY_USE_CASE.validate(frame).loc[0, "actual_productivity"] == 1.12


@pytest.mark.integration
def test_productivity_dates_categorical_builder_and_temporal_split(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    records = [
        _record()
        | {
            "date": date.strftime("%m/%d/%Y"),
            "team": team,
            "wip": None if team == 1 else 12.0,
        }
        for date in pd.date_range("2015-01-01", periods=20)
        for team in (1, 2)
    ]
    pd.DataFrame(records).to_parquet(raw / "features.parquet")
    pd.DataFrame(
        {"actual_productivity": np.linspace(0.3, 1.1, len(records))}
    ).to_parquet(raw / "targets.parquet")
    prepare_uci_snapshot(
        raw,
        tmp_path / "prepared.parquet",
        use_case=PRODUCTIVITY_USE_CASE,
        date_columns={"date": "%m/%d/%Y"},
    )
    assert get_use_case("productivity") is PRODUCTIVITY_USE_CASE
    create_split(
        PRODUCTIVITY_USE_CASE,
        dataset_name="prepared.parquet",
        settings=RuntimeSettings(data_dir=tmp_path),
    )
    parts = [
        pd.read_parquet(tmp_path / "splits" / f"default_{name}.parquet")
        for name in ("fit", "validation", "test", "monitoring")
    ]
    assert all(a.date.max() < b.date.min() for a, b in pairwise(parts))
    for train, validation in make_cv_splits(
        PRODUCTIVITY_USE_CASE, parts[0], n_splits=3
    ):
        assert parts[0].iloc[train].date.max() < parts[0].iloc[validation].date.min()
    features = parts[0].loc[:, list(PRODUCTIVITY_USE_CASE.feature_columns)]
    transformed = ProductivityFeatureBuilder().fit_transform(features)
    assert all(
        isinstance(transformed[name].dtype, pd.CategoricalDtype)
        for name in PRODUCTIVITY_USE_CASE.categorical_columns
    )
    pipeline = build_model_pipeline(
        DecisionTreeRegressor(random_state=42),
        PRODUCTIVITY_USE_CASE.build_feature_builder(),
    )
    pipeline.fit(features, parts[0].actual_productivity)
    assert np.isfinite(pipeline.predict(features)).all()


@pytest.mark.unit
def test_productivity_pipeline_uses_temporal_sample_monitoring() -> None:
    directory = Path(__file__).resolve().parents[3] / "pipeline" / "productivity"
    params = yaml.safe_load((directory / "params.yaml").read_text())
    main = yaml.safe_load((directory / "dvc.yaml").read_text())
    monitoring = yaml.safe_load((directory / "monitoring/dvc.yaml").read_text())
    fetch = shlex.split(main["stages"]["fetch_and_prepare_uci"]["cmd"])
    split = shlex.split(main["stages"]["create_split"]["cmd"])
    serve = shlex.split(monitoring["stages"]["serve_samples"]["cmd"])
    assert params["dataset_id"] == 597
    assert params["target_transform"]["name"] == "log1p"
    assert fetch[fetch.index("--date-column") + 1 :][:2] == ["date", "%m/%d/%Y"]
    assert split[split.index("--dataset_name") + 1] == "prepared.parquet"
    assert serve[serve.index("--drop_columns") + 1] == "actual_productivity"


@pytest.mark.integration
def test_missing_wip_survives_api_prediction_and_log_ingestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = pd.DataFrame([_record(), _record() | {"wip": 10.0, "team": 2}])
    model = build_model_pipeline(
        DecisionTreeRegressor(random_state=42),
        PRODUCTIVITY_USE_CASE.build_feature_builder(),
    ).fit(features, [0.5, 1.1])
    loaded = LoadedModel(
        model, ModelMetadata("productivity", None, 1, None), PRODUCTIVITY_USE_CASE
    )
    monkeypatch.setattr(api, "load_model", lambda **_: loaded)
    monkeypatch.delenv("MODEL_MANIFEST", raising=False)
    monkeypatch.setenv("LOGGING_DIR", str(tmp_path))
    monkeypatch.setenv("LOG_FEATURES", "true")
    with TestClient(api.create_app(PRODUCTIVITY_USE_CASE)) as client:
        response = client.post(
            "/predict", json=_record(), params={"timestamp": "2015-01-01T00:00:00"}
        )
    assert response.status_code == 200
    event = json.loads((tmp_path / "predictions.jsonl").read_text())
    assert event["features"]["wip"] is None
    ingest_prediction_logs(
        dataset_name="api_predictions",
        timestamp_column="date",
        jsonl_path=tmp_path / "predictions.jsonl",
        settings=RuntimeSettings(data_dir=tmp_path),
    )
    analysis = pd.read_parquet(tmp_path / "api_predictions")
    assert len(analysis) == 1
    assert pd.isna(analysis.loc[0, "wip"])
