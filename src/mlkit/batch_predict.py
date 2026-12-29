import logging
from pathlib import Path

import mlflow
import pandas as pd

from mlkit.config import ServingSettings
from mlkit.config.settings import RuntimeSettings
from mlkit.data import validate_data
from mlkit.data.forecasting import read_forecast_history
from mlkit.serving import Predictor, load_forecast_model, load_model
from mlkit.tracking import ForecastingManifest, TrainingManifest
from mlkit.use_cases import get_forecasting_use_case
from mlkit.use_cases.base import UseCase

logger = logging.getLogger(__name__)


def run_batch_prediction(
    df: pd.DataFrame,
    use_case: UseCase,
    tracking_uri: str | None = None,
    model_name: str | None = None,
    model_alias: str | None = None,
    model_version: int | None = None,
    manifest: TrainingManifest | None = None,
    *,
    settings: ServingSettings | None = None,
    add_prediction_timestamp: bool = False,
) -> pd.DataFrame:
    """Validate input data and return a DataFrame containing predictions.

    Args:
        df: Customer feature DataFrame to score.
        use_case: Use case to validate input data and load the correct model.
        tracking_uri: Optional MLflow tracking URI.
        model_name: Optional registered model name.
        model_alias: Optional registered model alias.
        model_version: Optional exact registered model version.
        manifest: Optional manifest identifying an exact registered or logged
            model.
        settings: Serving snapshot used for unspecified model settings.
        add_prediction_timestamp: Add a UTC prediction time when the input
            does not contain the use-case event-time column.

    Returns:
        Validated input data with model predictions.
    """
    try:
        logger.info("Starting batch prediction for %d rows.", len(df))
        df = validate_data(df=df, use_case=use_case)

        loaded_model = load_model(
            use_case=use_case,
            tracking_uri=tracking_uri,
            model_name=model_name,
            model_alias=model_alias,
            model_version=model_version,
            manifest=manifest,
            settings=settings,
        )

        predictor = Predictor(loaded_model)
        df_pred = predictor.predict_batch(
            df=df, add_prediction_timestamp=add_prediction_timestamp
        )

        logger.info("Generated %d predictions.", len(df_pred))
        for value in use_case.class_labels if use_case.task == "classification" else ():
            logger.info(
                "Average predicted probability for class %s: %.4f",
                value,
                df_pred[f"predicted_probability_{value}"].mean(),
            )
        return df_pred
    except Exception:
        logger.exception("Batch prediction failed.")
        raise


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
