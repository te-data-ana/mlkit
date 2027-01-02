"""Validate batch inputs and generate model predictions."""

import logging

import pandas as pd

from mlkit.config import ServingSettings
from mlkit.data import validate_data
from mlkit.serving.model_loader import load_model
from mlkit.serving.predictor import Predictor
from mlkit.tracking import TrainingManifest
from mlkit.use_cases.base import UseCase

__all__ = ["run_batch_prediction"]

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
