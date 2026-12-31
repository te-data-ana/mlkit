"""End-to-end forecasting with observed history and future covariates."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import BaseModel

from mlkit import cli
from mlkit.config.settings import RuntimeSettings
from mlkit.data.storage import write_parquet_dataset
from mlkit.forecasting.jobs.batch import predict_forecasting_job
from mlkit.forecasting.jobs.training import train_forecasting_job
from mlkit.forecasting.model_loader import load_forecast_model
from mlkit.tracking.manifest import ForecastingManifest
from mlkit.use_cases import ForecastingUseCase, register_forecasting_use_case
from tests.support import forecast_history


class Weather(BaseModel):
    """Known temperatures over the forecast horizon."""

    temperature: float


@pytest.mark.e2e
def test_forecast_manifest_scores_every_series_and_horizon_step(
    workflow_settings: RuntimeSettings, forecast_case: ForecastingUseCase
) -> None:
    case = replace(forecast_case, horizon=3, dynamic_features=Weather)
    register_forecasting_use_case(case)
    series = ("a", "b")
    history = forecast_history(periods=30, frequency=case.frequency, series=series)
    history["temperature"] = history["time"].dt.hour.astype(float)
    cutoff = history["time"].max()
    write_parquet_dataset(
        history, "history", timestamp_column="time", settings=workflow_settings
    )

    step = pd.Timedelta(case.frequency)
    horizon = pd.date_range(cutoff + step, periods=case.horizon, freq=step, unit="ns")
    expected_index = pd.MultiIndex.from_product(
        [series, horizon], names=["zone", "time"]
    )
    future = expected_index.to_frame(index=False)
    future["temperature"] = future["time"].dt.hour.astype(float)
    root = workflow_settings.project_root
    future_path = root / "future.parquet"
    future.to_parquet(future_path, index=False)
    config = root / "forecast.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": case.name,
                "random_state": 42,
                "model": {"model_alias": "linreg"},
                "training": {"n_jobs": 1},
                "forecast": {
                    "min_history": 4,
                    "season_length": 3,
                    "num_validation_windows": 2,
                    "features": {"lags": [1]},
                },
            }
        ),
        encoding="utf-8",
    )
    manifest_path = root / "manifest.json"
    metrics_path = root / "metrics.json"
    cli.main(
        [
            "forecast-train",
            "--config",
            str(config),
            "--dataset-name",
            "history",
            "--manifest",
            str(manifest_path),
            "--metrics",
            str(metrics_path),
            "--future-covariates",
            str(future_path),
        ]
    )
    manifest = ForecastingManifest.read(manifest_path)
    assert pd.Timestamp(manifest.training.cutoff) == cutoff
    assert np.isfinite(json.loads(metrics_path.read_text())["val_prediction_mae"])

    output = root / "forecast.parquet"
    cli.main(
        [
            "forecast-predict",
            "--use-case",
            case.name,
            "--dataset-name",
            "history",
            "--manifest",
            str(manifest_path),
            "--output",
            str(output),
            "--future-covariates",
            str(future_path),
        ]
    )
    actual = pd.read_parquet(output)
    assert list(actual.columns) == ["zone", "time", "prediction"]
    grid = actual[["zone", "time"]].assign(time=actual["time"].dt.as_unit("ns"))
    pd.testing.assert_index_equal(pd.MultiIndex.from_frame(grid), expected_index)
    assert np.isfinite(actual["prediction"]).all()


@pytest.mark.e2e
def test_forecast_job_scores_newer_history(
    workflow_settings: RuntimeSettings,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    register_forecasting_use_case(forecast_case)
    root = workflow_settings.project_root
    config = root / "forecast-newer-history.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": forecast_case.name,
                "model": {"model_alias": "linreg"},
                "forecast": {
                    "min_history": 12,
                    "season_length": 6,
                    "features": {
                        "lags": [1, 6, 12],
                        "date_features": ["hour"],
                        "lag_transforms": {
                            "RollingMean": [{"lags": [1], "params": {"window_size": 4}}]
                        },
                        "target_transforms": [{"name": "LocalStandardScaler"}],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    write_parquet_dataset(
        history_df, "history", timestamp_column="time", settings=workflow_settings
    )
    manifest_path = root / "forecast-newer-history-manifest.json"
    train_forecasting_job(config, "history", manifest_path)
    manifest = ForecastingManifest.read(manifest_path)

    later = history_df.groupby("zone", sort=True).tail(6).copy()
    later["time"] += pd.Timedelta(minutes=60)
    later["target"] += 5000
    history_df = pd.concat([history_df, later], ignore_index=True).sort_values(
        ["zone", "time"]
    )
    write_parquet_dataset(
        history_df,
        "history",
        timestamp_column="time",
        overwrite_partitions=True,
        settings=workflow_settings,
    )
    output = root / "predictions" / "forecast.parquet"
    predict_forecasting_job(forecast_case.name, "history", manifest_path, output)

    actual = pd.read_parquet(output)
    expected = load_forecast_model(use_case=forecast_case, manifest=manifest).predict(
        history_df
    )
    pd.testing.assert_frame_equal(actual, expected)
    assert actual["time"].min() == later["time"].max() + pd.Timedelta(minutes=10)
