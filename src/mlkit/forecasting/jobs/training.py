"""Train, evaluate, and publish a forecast from prepared history."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml

from mlkit.config.settings import RuntimeSettings
from mlkit.forecasting.config import ForecastConfig
from mlkit.forecasting.data import read_forecast_history
from mlkit.forecasting.tracking import log_forecast
from mlkit.forecasting.training import ForecastingTrainingResult, train_forecast
from mlkit.use_cases import get_forecasting_use_case

logger = logging.getLogger("mlkit.train")


def train_forecasting_job(
    config_path: Path,
    dataset_name: str,
    manifest_path: Path | None = None,
    *,
    metrics_path: Path | None = None,
    random_state: int | None = None,
    training_random_state: int | Literal["inherit"] | None = None,
    model_random_state: int | Literal["inherit"] | None = None,
    future_covariates: Path | None = None,
) -> ForecastingTrainingResult:
    """Train and log a forecast using a strict dedicated YAML configuration.

    Args:
        config_path: Path to YAML config; ``training.start`` and ``training.end``
            optionally limit the data read.
        dataset_name: Name of the month-partitioned prepared dataset.
        manifest_path: Optional manifest output path. Defaults to the data
            directory's manifests folder using the use case and model alias.
        metrics_path: Optional output path for aggregate evaluation metrics.
        random_state: Optional root seed overriding the configuration.
        training_random_state: Tuning and SHAP seed override or ``inherit``.
        model_random_state: Estimator seed override or ``inherit``.
        future_covariates: Future covariates for the logged model input example.

    Returns:
        Fitted forecast and evaluation result.

    Raises:
        ValueError: If MLflow tracking URI is not configured.
    """
    try:
        settings = RuntimeSettings()
        if settings.mlflow_tracking_uri is None:
            raise ValueError("MLflow tracking URI is not configured.")

        config = ForecastConfig.model_validate(
            yaml.safe_load(config_path.read_text(encoding="utf-8"))
        )
        root_seed = config.random_state if random_state is None else random_state
        training_seed = (
            config.seeds.training
            if training_random_state is None
            else training_random_state
        )
        model_seed = (
            config.seeds.model if model_random_state is None else model_random_state
        )
        use_case = get_forecasting_use_case(name=config.use_case)
        if manifest_path is None:
            if any(
                separator in value
                for value in (use_case.name, config.model.model_alias)
                for separator in ("/", "\\")
            ):
                raise ValueError(
                    "Forecast use case name and model alias cannot contain path "
                    "separators when using the default manifest path."
                )
            manifest_path = (
                settings.data_dir
                / "manifests"
                / f"{use_case.name}-{config.model.model_alias}-forecast.json"
            )
        logger.info(
            "Loaded forecast configuration '%s': use case '%s', dataset '%s', "
            "model '%s', tuning %s, registration %s.",
            config_path,
            config.use_case,
            dataset_name,
            config.model.model_alias,
            "enabled" if config.tuning.enabled else "disabled",
            "enabled" if config.registration.enabled else "disabled",
        )
        df = read_forecast_history(
            dataset_name=dataset_name,
            use_case=use_case,
            start=config.training.start,
            end=config.training.end,
            settings=settings,
        )
        logger.info("Loaded %d forecast history rows.", len(df))
        result = train_forecast(
            use_case=use_case,
            df=df,
            model_alias=config.model.model_alias,
            min_history=config.forecast.min_history,
            season_length=config.forecast.season_length,
            features=config.forecast.features,
            model_params=config.model.model_params,
            early_stopping=config.model.early_stopping,
            random_state=root_seed,
            training_random_state=None if training_seed == "inherit" else training_seed,
            model_random_state=None if model_seed == "inherit" else model_seed,
            n_jobs=config.training.n_jobs,
            num_validation_windows=config.forecast.num_validation_windows,
            step_size=config.forecast.step_size,
            refit_every=config.forecast.refit_every,
            tuning=config.tuning,
        )

        history_df = df.loc[df[use_case.time_column] <= result.cutoff]
        digest = hashlib.sha256(
            pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
        ).hexdigest()
        provenance = {
            "dataset_name": dataset_name,
            "data_window": config.training.model_dump(include={"start", "end"}),
            "data_sha256": digest,
            "rows": len(df),
            "first_timestamp": df[use_case.time_column].min().isoformat(),
            "last_timestamp": df[use_case.time_column].max().isoformat(),
            "validation_origins": sorted(
                pd.Timestamp(value).isoformat()
                for value in result.predictions["origin"].unique()
            ),
            "fitted_cutoff": result.cutoff.isoformat(),
        }
        audit_path = settings.data_dir / f"{dataset_name}.audit.json"
        if audit_path.exists():
            provenance["source_audit"] = json.loads(
                audit_path.read_text(encoding="utf-8")
            )

        log_forecast(
            use_case=use_case,
            result=result,
            history_df=history_df,
            config_path=config_path,
            tracking_uri=settings.mlflow_tracking_uri,
            artifact_dir=settings.artifact_dir,
            manifest_path=manifest_path,
            register_model=config.registration.enabled,
            provenance=provenance,
            future_example=pd.read_parquet(future_covariates)
            if future_covariates
            else None,
        )
        logger.info(
            "Forecast logged to MLflow and manifest published to '%s'.", manifest_path
        )
        if metrics_path is not None:
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(
                json.dumps(result.metrics, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            logger.info("Forecast metrics written to '%s'.", metrics_path)
        logger.info("Forecast training job completed for dataset '%s'.", dataset_name)
        return result
    except Exception:
        logger.exception(
            "Forecast training job failed for config '%s' and dataset '%s'.",
            config_path,
            dataset_name,
        )
        raise
