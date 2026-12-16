"""Offline forecasting training and batch prediction integration."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import LocalStandardScaler
from pydantic import ValidationError

from mlkit.batch_predict import predict_forecasting_job
from mlkit.config.schemas import ForecastConfig
from mlkit.tracking.manifest import ForecastingManifest
from mlkit.train import train_forecasting_job
from mlkit.use_cases import ForecastingUseCase


@pytest.mark.unit
def test_forecast_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ForecastConfig.model_validate(
            {"use_case": "sample", "model_alias": "linreg", "unknown": True}
        )


@pytest.mark.integration
def test_forecast_training_and_batch_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    forecast_case = replace(
        forecast_case,
        mlforecast_params={
            **forecast_case.mlforecast_params,
            "lag_transforms": {1: [RollingMean(window_size=4)]},
            "target_transforms": [LocalStandardScaler()],
        },
    )
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(
        "mlkit.train.get_forecasting_use_case", lambda name: forecast_case
    )
    monkeypatch.setattr(
        "mlkit.batch_predict.get_forecasting_use_case", lambda name: forecast_case
    )

    config = tmp_path / "config.yaml"
    config.write_text("use_case: sample\nmodel_alias: linreg\n", encoding="utf-8")
    data = tmp_path / "history.parquet"
    history_df.to_parquet(data, index=False)
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "predictions" / "forecast.parquet"

    result = train_forecasting_job(
        config_path=config,
        data_path=data,
        manifest_path=manifest_path,
    )

    manifest = ForecastingManifest.read(manifest_path)
    assert pd.Timestamp(manifest.training.cutoff) == result.cutoff

    history_df.loc[history_df["time"] > result.cutoff, "target"] += 5000
    history_df.to_parquet(data, index=False)

    predict_forecasting_job(
        use_case_name="sample",
        data_path=data,
        manifest_path=manifest_path,
        output_path=output,
    )

    actual = pd.read_parquet(output)
    expected = (
        result.predictions.query("split == 'test'")[["zone", "time", "prediction"]]
        .sort_values(["zone", "time"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(actual, expected)
