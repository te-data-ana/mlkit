"""Batch forecast prediction from an exact model and observed history."""

from pathlib import Path

import mlflow
import pandas as pd

from mlkit.config.settings import RuntimeSettings
from mlkit.forecasting.data import read_forecast_history
from mlkit.forecasting.model_loader import load_forecast_model
from mlkit.tracking.manifest import ForecastingManifest
from mlkit.use_cases import get_forecasting_use_case


def predict_forecasting_job(
    use_case_name: str,
    dataset_name: str,
    manifest_path: Path,
    output_path: Path,
    *,
    start: str | None = None,
    end: str | None = None,
    future_covariates: Path | None = None,
) -> None:
    """Load an exact forecast and predict from the supplied observed history.

    Args:
        use_case_name: Name of the forecasting use case.
        dataset_name: Name of the month-partitioned prepared dataset.
        manifest_path: Path to forecast manifest.
        output_path: Path to save predictions.
        start: Optional inclusive start of the history to read; requires ``end``.
        end: Optional inclusive end of the history to read.
        future_covariates: Optional Parquet file with future dynamic features.

    Raises:
        ValueError: If MLflow tracking URI is not configured.
    """
    settings = RuntimeSettings()
    if settings.mlflow_tracking_uri is None:
        raise ValueError("MLflow tracking URI is not configured.")
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    use_case = get_forecasting_use_case(name=use_case_name)
    manifest = ForecastingManifest.read(manifest_path)
    model = load_forecast_model(use_case=use_case, manifest=manifest)
    df = read_forecast_history(
        dataset_name=dataset_name,
        use_case=use_case,
        start=start,
        end=end,
        settings=settings,
    )
    if future_covariates is not None:
        future = pd.read_parquet(future_covariates)
        if use_case.target_column in future.columns:
            raise ValueError("Future covariates must not contain targets.")
        df = pd.concat([df, future], ignore_index=True)
    prediction = model.predict(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction.to_parquet(output_path, index=False)
