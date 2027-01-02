"""Test loading forecasting models."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from mlkit.forecasting import model_loader as forecast_loader
from mlkit.tracking.manifest import (
    ForecastingManifest,
    LoggedModelReference,
    ManifestForecast,
    ManifestModel,
    ManifestRun,
)
from mlkit.use_cases import ForecastingUseCase


@pytest.fixture
def forecast_loader_setup(
    forecast_case: ForecastingUseCase, monkeypatch: pytest.MonkeyPatch
) -> tuple[ForecastingManifest, Mock, Mock]:
    manifest = ForecastingManifest(
        run=ManifestRun(run_id="run"),
        model=ManifestModel(
            use_case=forecast_case.name,
            model_name="sample-forecast-model",
            model_version=None,
            model_reference=LoggedModelReference(
                model_uri="models:/id", model_uuid="id"
            ),
        ),
        training=ManifestForecast.from_use_case(
            use_case=forecast_case,
            min_history=12,
            series_ids=("a", "b", "c"),
            cutoff="2020-01-01T10:00:00",
        ),
    )
    client = Mock()
    client.get_logged_model.return_value = SimpleNamespace(source_run_id="run")
    model = Mock()
    model.metadata.metadata = {
        "contract": {
            "use_case": {"name": forecast_case.name},
            "prediction": manifest.to_dict()["prediction"],
        }
    }
    monkeypatch.setattr(forecast_loader.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(
        forecast_loader.mlflow.pyfunc, "load_model", Mock(return_value=model)
    )
    return manifest, client, model


def test_load_forecast_checks_use_case_contract(
    forecast_case: ForecastingUseCase,
    forecast_loader_setup: tuple[ForecastingManifest, Mock, Mock],
) -> None:
    manifest, client, model = forecast_loader_setup

    class WeatherFeatures(BaseModel):
        weather: float

    with pytest.raises(ValueError, match="use case"):
        forecast_loader.load_forecast_model(
            use_case=replace(forecast_case, name="different"), manifest=manifest
        )
    changed_fields = [
        ("series_column", "region"),
        ("time_column", "date"),
        ("target_column", "value"),
        ("horizon", forecast_case.horizon + 1),
        ("frequency", "600s"),
        ("target_type", "count"),
        ("dynamic_features", WeatherFeatures),
    ]
    for field, value in changed_fields:
        with pytest.raises(ValueError, match="use case contract"):
            forecast_loader.load_forecast_model(
                use_case=replace(forecast_case, **{field: value}), manifest=manifest
            )
    client.get_logged_model.assert_not_called()
    assert (
        forecast_loader.load_forecast_model(
            use_case=replace(forecast_case, description="New description"),
            manifest=manifest,
        )
        is model
    )
    client.get_model_version.assert_not_called()


def test_load_forecast_rejects_mismatched_metadata_or_run(
    forecast_case: ForecastingUseCase,
    forecast_loader_setup: tuple[ForecastingManifest, Mock, Mock],
) -> None:
    manifest, _, model = forecast_loader_setup
    altered_training = replace(manifest.training, horizon=forecast_case.horizon + 1)
    with pytest.raises(ValueError, match="model prediction contract"):
        forecast_loader.load_forecast_model(
            use_case=replace(forecast_case, horizon=altered_training.horizon),
            manifest=replace(manifest, training=altered_training),
        )
    with pytest.raises(ValueError, match="model prediction contract"):
        forecast_loader.load_forecast_model(
            use_case=replace(forecast_case, target_type="count"),
            manifest=replace(
                manifest, training=replace(manifest.training, target_type="count")
            ),
        )
    with pytest.raises(ValueError, match="logged model run"):
        forecast_loader.load_forecast_model(
            use_case=forecast_case,
            manifest=replace(manifest, run=replace(manifest.run, run_id="different")),
        )
    model.metadata.metadata = None
    with pytest.raises(ValueError, match="model prediction contract"):
        forecast_loader.load_forecast_model(use_case=forecast_case, manifest=manifest)


def test_load_forecast_validates_registered_model_identity(
    forecast_case: ForecastingUseCase,
    forecast_loader_setup: tuple[ForecastingManifest, Mock, Mock],
) -> None:
    manifest, client, model = forecast_loader_setup
    manifest = replace(manifest, model=replace(manifest.model, model_version=1))
    client.get_model_version.return_value = SimpleNamespace(
        run_id="run", source="models:/id", model_id="id"
    )
    assert (
        forecast_loader.load_forecast_model(use_case=forecast_case, manifest=manifest)
        is model
    )
    client.get_model_version.assert_called_once_with(
        name="sample-forecast-model", version="1"
    )
    client.get_model_version.return_value.source = "models:/other"
    with pytest.raises(ValueError, match="Registered forecast model"):
        forecast_loader.load_forecast_model(use_case=forecast_case, manifest=manifest)
