import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import BaseModel

from mlkit.tracking.manifest import (
    ForecastingManifest,
    LoggedModelReference,
    ManifestForecast,
    ManifestModel,
    ManifestRun,
    TrainingManifest,
)
from mlkit.use_cases import ForecastingUseCase
from mlkit.use_cases.forecasting import ForecastTargetType


class WeatherFeatures(BaseModel):
    weather: float


@pytest.mark.unit
def test_regression_manifest_round_trip(tmp_path: Path) -> None:
    payload = {
        "run_id": "run",
        "use_case": "regression_uc",
        "model": {
            "name": "regression-model",
            "version": 1,
            "uri": "models:/one",
            "id": "one",
        },
        "prediction": {
            "task": "regression",
            "target_column": "target",
            "target_values": {
                "kind": "continuous",
                "schema": {"minimum": 0, "type": "number"},
            },
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload))
    manifest = TrainingManifest.read(path)
    assert manifest.training.task == "regression"
    assert json.loads(manifest.serialize()) == payload
    payload["prediction"]["threshold"] = 0.5
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Regression manifest"):
        TrainingManifest.read(path)


@pytest.mark.unit
@pytest.mark.parametrize("registered", [True, False])
def test_manifest_round_trip(
    tmp_path: Path, training_manifest_factory, registered: bool
) -> None:
    manifest = training_manifest_factory()
    if not registered:
        manifest = replace(manifest, model=replace(manifest.model, model_version=None))
    path = tmp_path / "manifest.json"
    manifest.write(path)
    assert TrainingManifest.read(path) == manifest
    assert set(json.loads(path.read_text())) == {
        "run_id",
        "use_case",
        "model",
        "prediction",
    }


@pytest.mark.unit
def test_multiclass_manifest_round_trip(
    tmp_path: Path, training_manifest_factory
) -> None:
    manifest = training_manifest_factory()
    manifest = replace(
        manifest,
        training=replace(
            manifest.training,
            target_values={"kind": "classes", "classes": [0, 1, 2]},
            class_selection_strategy="argmax",
            threshold=None,
        ),
    )
    path = tmp_path / "manifest.json"
    manifest.write(path)
    assert TrainingManifest.read(path) == manifest


@pytest.mark.unit
@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("root", "run_id", ""),
        ("model", "version", 0),
        ("model", "id", ""),
        ("prediction", "class_selection_strategy", "argmax"),
        ("prediction", "threshold", float("nan")),
        ("prediction", "threshold", True),
        ("prediction", "threshold", 1.1),
    ],
)
def test_manifest_rejects_invalid_data(
    tmp_path: Path, training_manifest_factory, section: str, key: str, value
) -> None:
    payload = training_manifest_factory().to_dict()
    target = payload if section == "root" else payload[section]
    target[key] = value
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        TrainingManifest.read(path)


@pytest.mark.unit
def test_multiclass_manifest_rejects_threshold(
    tmp_path: Path, training_manifest_factory
) -> None:
    payload = training_manifest_factory().to_dict()
    payload["prediction"].update(
        target_values={"kind": "classes", "classes": [0, 1, 2]},
        class_selection_strategy="argmax",
        threshold=0.5,
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="multiclass"):
        TrainingManifest.read(path)


@pytest.mark.unit
def test_manifest_rejects_missing_task_and_invalid_target_values(
    tmp_path: Path, training_manifest_factory
) -> None:
    payload = training_manifest_factory().to_dict()
    path = tmp_path / "manifest.json"
    payload["prediction"].pop("task")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid task"):
        TrainingManifest.read(path)
    payload = training_manifest_factory().to_dict()
    payload["prediction"]["target_values"]["classes"] = [0, 0]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="target classes"):
        TrainingManifest.read(path)


@pytest.mark.unit
@pytest.mark.parametrize("version", [None, 2])
def test_forecasting_manifest_round_trip(
    tmp_path: Path, version: int | None, forecast_case: ForecastingUseCase
) -> None:
    manifest = ForecastingManifest(
        run=ManifestRun("run"),
        model=ManifestModel(
            use_case="sample",
            model_name="sample-forecast-model",
            model_version=version,
            model_reference=LoggedModelReference("models:/id", "id"),
        ),
        training=ManifestForecast.from_use_case(
            use_case=forecast_case,
            min_history=12,
            series_ids=("a", "b"),
            cutoff="2020-01-01T10:00:00",
        ),
    )
    path = tmp_path / "manifest.json"
    manifest.write(path)
    assert ForecastingManifest.read(path) == manifest
    payload = json.loads(path.read_text())
    assert payload["model"]["version"] == version
    assert payload["prediction"] == {
        "task": "forecasting",
        "series_column": "zone",
        "time_column": "time",
        "target_column": "target",
        "frequency": "10min",
        "horizon": 6,
        "min_history": 12,
        "series_ids": ["a", "b"],
        "cutoff": "2020-01-01T10:00:00",
        "target_type": "continuous",
    }
    assert json.loads(manifest.serialize()) == manifest.to_dict() == payload


@pytest.mark.unit
@pytest.mark.parametrize(
    "target_type", ["continuous", "nonnegative_continuous", "count"]
)
@pytest.mark.parametrize("dynamic_features", [None, WeatherFeatures])
def test_forecast_manifest_target_and_dynamic_feature_round_trip(
    forecast_case: ForecastingUseCase,
    target_type: ForecastTargetType,
    dynamic_features: type[BaseModel] | None,
) -> None:
    case = replace(
        forecast_case, target_type=target_type, dynamic_features=dynamic_features
    )
    snapshot = ManifestForecast.from_use_case(
        case, min_history=12, series_ids=("a",), cutoff="2020-01-01T10:00:00"
    )
    payload = snapshot.to_dict()
    assert payload["target_type"] == target_type
    assert ManifestForecast._from_dict(payload, use_case_name=case.name) == snapshot
    if not dynamic_features:
        payload["dynamic_features"] = []
        assert ManifestForecast._from_dict(payload, use_case_name=case.name) == snapshot


@pytest.mark.unit
@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("root", "run_id", ""),
        ("model", "name", None),
        ("model", "version", "1"),
        ("model", "version", 0),
        ("model", "uri", "models:/other"),
        ("prediction", "task", "regression"),
        ("prediction", "series_column", ""),
        ("prediction", "time_column", "zone"),
        ("prediction", "frequency", "ME"),
        ("prediction", "frequency", "-1h"),
        ("prediction", "target_type", "unknown"),
        ("prediction", "target_type", None),
        ("prediction", "dynamic_features", "weather"),
        ("prediction", "dynamic_features", ["weather", "weather"]),
        ("prediction", "dynamic_features", [""]),
        ("prediction", "dynamic_features", ["target"]),
        ("prediction", "dynamic_features", [42]),
        ("prediction", "fourier", "invalid"),
        ("prediction", "fourier", [{"season_length": 12}]),
        ("prediction", "fourier", [{"season_length": 12, "k": 6}]),
        (
            "prediction",
            "fourier",
            [{"season_length": 12, "k": 1}, {"season_length": 24, "k": 2}],
        ),
        ("prediction", "nonnegative_predictions", True),
        ("prediction", "horizon", True),
        ("prediction", "horizon", 0),
        ("prediction", "min_history", 0),
        ("prediction", "min_history", True),
        ("prediction", "series_ids", []),
        ("prediction", "series_ids", ["a", "a"]),
        ("prediction", "cutoff", "NaT"),
        ("prediction", "cutoff", "2020-01-01T00:00:00+00:00"),
    ],
)
def test_forecasting_manifest_rejects_invalid_data(
    tmp_path: Path,
    forecast_case: ForecastingUseCase,
    section: str,
    key: str,
    value: object,
) -> None:
    payload = {
        "run_id": "run",
        "use_case": "sample",
        "model": {
            "name": "sample-forecast-model",
            "version": None,
            "uri": "models:/id",
            "id": "id",
        },
        "prediction": ManifestForecast.from_use_case(
            use_case=forecast_case,
            min_history=12,
            series_ids=("a",),
            cutoff="2020-01-01T00:00:00",
        ).to_dict(),
    }
    target = payload if section == "root" else payload[section]
    target[key] = value
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((TypeError, ValueError)):
        ForecastingManifest.read(path)


@pytest.mark.unit
def test_forecast_manifest_rejects_missing_and_invalid_snapshot_on_write(
    tmp_path: Path, forecast_case: ForecastingUseCase
) -> None:
    training = ManifestForecast.from_use_case(
        use_case=forecast_case,
        min_history=12,
        series_ids=("a",),
        cutoff="2020-01-01T00:00:00",
    )
    manifest = ForecastingManifest(
        run=ManifestRun("run"),
        model=ManifestModel(
            use_case="sample",
            model_name="sample-forecast-model",
            model_version=None,
            model_reference=LoggedModelReference("models:/id", "id"),
        ),
        training=training,
    )
    with pytest.raises(ValueError, match="horizon"):
        replace(manifest, training=replace(training, horizon=0)).serialize()
    payload = manifest.to_dict()
    del payload["prediction"]["min_history"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="prediction fields"):
        ForecastingManifest.read(path)
    payload = manifest.to_dict()
    del payload["prediction"]["target_type"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="prediction fields"):
        ForecastingManifest.read(path)
