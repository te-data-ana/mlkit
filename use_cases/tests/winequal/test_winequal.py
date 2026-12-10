"""Tests for the wine quality regression use case."""

import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
import yaml
from dvc.repo import Repo
from fastapi.testclient import TestClient
from pydantic import ValidationError
from scipy.special import logit
from sklearn.ensemble import RandomForestRegressor
from use_cases.winequal import WINEQUAL_USE_CASE, WinequalInputFeatures
from use_cases.winequal.target_transform import forward, inverse

from mlkit.config import RuntimeSettings, load_config
from mlkit.data.ingestion import ingest_prediction_logs
from mlkit.data.uci import fetch_uci_snapshot, prepare_uci_snapshot
from mlkit.models import build_model_pipeline
from mlkit.serving import api
from mlkit.serving.model_loader import LoadedModel, ModelMetadata
from mlkit.serving.predictor import Predictor
from mlkit.use_cases import get_use_case

pytestmark = pytest.mark.usecase
ROOT = Path(__file__).resolve().parents[3]


def _record() -> dict[str, float | str]:
    return {
        "fixed_acidity": 7.4,
        "volatile_acidity": 0.7,
        "citric_acid": 0.0,
        "residual_sugar": 1.9,
        "chlorides": 0.076,
        "free_sulfur_dioxide": 11.5,
        "total_sulfur_dioxide": 34.0,
        "density": 0.9978,
        "p_h": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4,
        "color": "red",
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("color", "rose"),
        ("alcohol", -1),
        ("p_h", float("nan")),
        ("density", float("inf")),
        ("free_sulfur_dioxide", None),
    ],
)
def test_invalid_features(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        WinequalInputFeatures.model_validate(_record() | {field: value})


@pytest.mark.unit
def test_contract_and_target_validation() -> None:
    assert get_use_case("winequal") is WINEQUAL_USE_CASE
    assert WINEQUAL_USE_CASE.split_strategy == "random"
    assert WINEQUAL_USE_CASE.categorical_columns == ("color",)
    rows = pd.DataFrame(
        [_record() | {"quality": 0}, _record() | {"color": "white", "quality": 10}]
    )
    result = WINEQUAL_USE_CASE.validate(rows)
    assert result["free_sulfur_dioxide"].tolist() == [11.5, 11.5]
    assert result["quality"].tolist() == [0, 10]
    for value in (-1, 10.1, 3.5, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            WINEQUAL_USE_CASE.validate(pd.DataFrame([_record() | {"quality": value}]))
    missing = _record()
    del missing["color"]
    with pytest.raises(ValidationError):
        WinequalInputFeatures.model_validate(missing)


@pytest.mark.unit
def test_target_transform_roundtrip_and_bounds() -> None:
    scores = np.arange(11, dtype=float).reshape(-1, 1)
    np.testing.assert_array_equal(inverse(forward(scores)), scores)
    values = np.array([[-1000.0], [1000.0], [logit(0.45)], [logit(0.55)]])
    np.testing.assert_array_equal(inverse(values).ravel(), [0, 10, 4, 6])
    for invalid in ([[11.0]], [[-1.0]], [[float("nan")]], [1.0], [[1.0, 2.0]]):
        with pytest.raises(ValueError):
            forward(invalid)
    for invalid in ([[float("inf")]], [1.0], [[1.0, 2.0]]):
        with pytest.raises(ValueError):
            inverse(invalid)


@pytest.mark.integration
def test_uci_snapshot_includes_color_and_deduplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _record()
    del row["color"]
    row["pH"] = row.pop("p_h")
    features = pd.DataFrame([row, row, row])
    targets = pd.DataFrame({"quality": [5, 5, 5]})
    original = features.assign(
        quality=targets["quality"], color=["red", "red", "white"]
    )
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=features, targets=targets, ids=None, original=original
        ),
        variables=pd.DataFrame(
            [{"name": name, "role": "Feature"} for name in features.columns]
            + [
                {"name": "quality", "role": "Target"},
                {"name": "color", "role": "Other"},
            ]
        ),
        metadata={},
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    fetch_uci_snapshot(186, tmp_path / "raw", include_other=["color"])
    prepare_uci_snapshot(
        tmp_path / "raw",
        tmp_path / "prepared.parquet",
        use_case=WINEQUAL_USE_CASE,
        deduplicate=True,
    )
    result = pd.read_parquet(tmp_path / "prepared.parquet")
    assert result["color"].tolist() == ["red", "white"]
    assert result["p_h"].tolist() == [3.51, 3.51]


@pytest.mark.integration
def test_trained_model_reload_and_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _ = load_config(ROOT / "pipeline/winequal/params.yaml")
    rows = pd.DataFrame(
        [
            _record() | {"color": "red" if i % 2 else "white", "alcohol": 8.0 + i / 10}
            for i in range(12)
        ]
    )
    model = build_model_pipeline(
        RandomForestRegressor(n_estimators=5, random_state=42),
        WINEQUAL_USE_CASE.build_feature_builder(),
        target_transform=config.target_transform,
    ).fit(rows, np.arange(12) % 11)
    predictions = model.predict(rows)
    assert np.all((0 <= predictions) & (predictions <= 10))
    np.testing.assert_array_equal(predictions, np.rint(predictions))
    path = tmp_path / "model"
    mlflow.sklearn.save_model(
        model,
        str(path),
        serialization_format="skops",
        skops_trusted_types=[
            "mlkit.models.features.IdentityFeatureBuilder",
            "mlkit.models.target_transform.TargetTransformer",
            "sklearn.compose._column_transformer.make_column_selector",
            "sklearn.tree._tree.Tree",
            "numpy.dtype",
            "numpy.number",
        ],
    )
    loaded = mlflow.sklearn.load_model(str(path))
    np.testing.assert_array_equal(loaded.predict(rows), predictions)
    predictor = Predictor(
        LoadedModel(loaded, ModelMetadata("winequal", None, 1, None), WINEQUAL_USE_CASE)
    )
    assert (
        predictor.predict(
            WinequalInputFeatures.model_validate(rows.iloc[0].to_dict())
        ).predicted_value
        == predictions[0]
    )
    np.testing.assert_array_equal(
        predictor.predict_batch(rows)["predicted_value"], predictions
    )
    monkeypatch.setattr(
        api,
        "load_model",
        lambda **_: LoadedModel(
            loaded, ModelMetadata("winequal", None, 1, None), WINEQUAL_USE_CASE
        ),
    )
    monkeypatch.delenv("MODEL_MANIFEST", raising=False)
    monkeypatch.setenv("LOGGING_DIR", str(tmp_path))
    monkeypatch.setenv("LOG_FEATURES", "true")
    with TestClient(api.create_app(WINEQUAL_USE_CASE)) as client:
        response = client.post("/predict", json=rows.iloc[0].to_dict())
    assert response.status_code == 200
    assert response.json()["predicted_value"] == predictions[0]
    event = json.loads((tmp_path / "predictions.jsonl").read_text())
    assert event["predicted_value"] == predictions[0]
    assert event["features"]["color"] == rows.iloc[0]["color"]
    ingest_prediction_logs(
        "api_predictions",
        "timestamp",
        tmp_path / "predictions.jsonl",
        settings=RuntimeSettings(data_dir=tmp_path),
    )
    analysis = pd.read_parquet(tmp_path / "api_predictions")
    assert analysis["color"].tolist() == [rows.iloc[0]["color"]]
    assert analysis["predicted_value"].tolist() == [predictions[0]]


@pytest.mark.dvc
@pytest.mark.integration
def test_wine_pipeline_configuration() -> None:
    config, _ = load_config(ROOT / "pipeline/winequal/params.yaml")
    assert config.use_case == "winequal"
    params = yaml.safe_load((ROOT / "pipeline/winequal/params.yaml").read_text())
    assert params["monitoring"]["source_analysis"] == "api"
    with Repo(str(ROOT)) as repo:
        stages = {s.addressing: s for s in repo.index.stages}
        fetch = shlex.split(
            stages["pipeline/winequal/dvc.yaml:fetch_and_prepare_uci"].cmd
        )
        serve = shlex.split(
            stages["pipeline/winequal/monitoring/dvc.yaml:serve_samples"].cmd
        )
        monitor = shlex.split(
            stages["pipeline/winequal/monitoring/dvc.yaml:monitor"].cmd
        )
        assert fetch[fetch.index("--include-other") + 1] == "color"
        assert serve[serve.index("--drop_columns") + 1] == "quality"
        assert serve[serve.index("--sample_size") + 1] == "400"
        assert monitor[monitor.index("--source_analysis") + 1] == "api"
        assert monitor[monitor.index("--analysis_dataset") + 1] == "api_predictions"
