"""Tests for forecast MLflow persistence."""

import json
import logging
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mlflow
import pandas as pd
import pytest

from mlkit.config.forecasting import ForecastFeatures
from mlkit.serving import load_forecast_model
from mlkit.tracking.forecasting import log_forecast
from mlkit.tracking.manifest import ForecastingManifest
from mlkit.training.forecasting import predict_forecast, train_forecast
from mlkit.use_cases import ForecastingUseCase


@pytest.mark.integration
@pytest.mark.parametrize("register_model", [False, True])
def test_mlflow_forecast_roundtrip(
    tmp_path: Path,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    register_model: bool,
) -> None:
    features = ForecastFeatures.model_validate(
        {
            "lags": [1, 6, 12],
            "date_features": ["hour"],
            "lag_transforms": {
                "RollingMean": [{"lags": [1], "params": {"window_size": 4}}]
            },
            "target_transforms": [{"name": "LocalStandardScaler"}],
        }
    )
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=features,
    )
    data = history_df.loc[history_df["time"] <= result.cutoff]
    config = tmp_path / "config.yaml"
    config.write_text("model_alias: linreg\n", encoding="utf-8")
    path = tmp_path / "manifest.json"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    log_forecast(
        use_case=forecast_case,
        result=result,
        history_df=data,
        config_path=config,
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        manifest_path=path,
        register_model=register_model,
    )
    mlflow.set_tracking_uri(tracking_uri)
    manifest = ForecastingManifest.read(path)
    assert manifest.model.model_name == "sample-forecast-model"
    assert (manifest.model.model_version is not None) == register_model
    if register_model:
        loaded_model = load_forecast_model(use_case=forecast_case, manifest=manifest)
    else:
        with patch.object(
            mlflow.MlflowClient, "get_model_version", side_effect=AssertionError
        ):
            loaded_model = load_forecast_model(
                use_case=forecast_case, manifest=manifest
            )
    assert (
        loaded_model.metadata.metadata["contract"]["prediction"]
        == manifest.to_dict()["prediction"]
    )
    fitted_scaler = result.model.ts.target_transforms[0].scaler_
    expected = predict_forecast(
        model=result.model,
        use_case=forecast_case,
        history_df=data,
        min_history=result.min_history,
        series_ids=result.series_ids,
        fitted_cutoff=result.cutoff,
    )
    pd.testing.assert_frame_equal(loaded_model.predict(data), expected)
    pd.testing.assert_frame_equal(loaded_model.predict(data), expected)
    with pytest.raises(ValueError, match="insufficient history"):
        loaded_model.predict(data.groupby("zone").tail(result.min_history - 1))
    assert result.model.ts.target_transforms[0].scaler_ is fitted_scaler
    pd.testing.assert_frame_equal(
        predict_forecast(
            model=result.model,
            use_case=forecast_case,
            history_df=data,
            min_history=result.min_history,
            series_ids=result.series_ids,
            fitted_cutoff=result.cutoff,
        ),
        expected,
    )
    with pytest.raises(ValueError, match="exactly"):
        loaded_model.predict(data.assign(weather=1))
    payload = json.loads(path.read_text())
    payload["prediction"]["min_history"] = 13
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="model prediction contract"):
        load_forecast_model(
            use_case=forecast_case,
            manifest=ForecastingManifest.read(path),
        )


@pytest.mark.integration
def test_log_forecast_rejects_changed_prediction_contract(
    tmp_path: Path,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
    )
    with pytest.raises(ValueError, match="use case contract"):
        log_forecast(
            use_case=replace(forecast_case, horizon=forecast_case.horizon + 1),
            result=result,
            history_df=history_df,
            config_path=tmp_path / "config.yaml",
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            artifact_dir=tmp_path / "artifacts",
            manifest_path=tmp_path / "manifest.json",
        )
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.integration
def test_log_forecast_omits_undefined_numeric_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
    )
    result.metrics["validation_prediction_mase"] = None
    caplog.set_level(logging.WARNING, logger="mlkit.tracking.forecasting")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model_alias: linreg\n", encoding="utf-8")

    with patch("mlkit.tracking.forecasting.mlflow.log_metrics") as log_metrics:
        log_forecast(
            use_case=forecast_case,
            result=result,
            history_df=history_df.loc[history_df["time"] <= result.cutoff],
            config_path=config_path,
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            artifact_dir=tmp_path / "artifacts",
            manifest_path=tmp_path / "manifest.json",
        )

    logged = log_metrics.call_args.kwargs["metrics"]
    assert "validation_prediction_mase" not in logged
    assert "validation_prediction_mae" in logged
    assert "validation_prediction_mase" in caplog.text


@pytest.mark.integration
def test_failed_forecast_run_does_not_publish_manifest(
    tmp_path: Path,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
    )
    config = tmp_path / "config.yaml"
    config.write_text("model_alias: linreg\n", encoding="utf-8")
    path = tmp_path / "manifest.json"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    with (
        patch.object(
            ForecastingManifest, "serialize", side_effect=ValueError("invalid")
        ),
        pytest.raises(ValueError, match="invalid"),
    ):
        log_forecast(
            use_case=forecast_case,
            result=result,
            history_df=history_df.loc[history_df["time"] <= result.cutoff],
            config_path=config,
            tracking_uri=tracking_uri,
            artifact_dir=tmp_path / "artifacts",
            manifest_path=path,
        )
    assert not path.exists()
