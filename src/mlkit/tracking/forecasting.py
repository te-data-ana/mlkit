"""MLflow persistence for the separate forecasting prediction contract."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.models import ModelSignature, infer_signature

from mlkit.tracking.manifest import (
    ForecastingManifest,
    LoggedModelReference,
    ManifestForecast,
    ManifestModel,
    ManifestRun,
)
from mlkit.tracking.mlflow import training_run
from mlkit.tracking.registry import ModelRegistry
from mlkit.training.forecasting import ForecastingTrainingResult, predict_forecast
from mlkit.use_cases import ForecastingUseCase

logger = logging.getLogger(__name__)


class ForecastPythonModel(mlflow.pyfunc.PythonModel):
    """Expose validated forecast prediction as an MLflow pyfunc model."""

    def __init__(
        self, use_case: ForecastingUseCase, result: ForecastingTrainingResult
    ) -> None:
        self.use_case = use_case
        self.model = result.model
        self.min_history = result.min_history
        self.series_ids = result.series_ids
        self.fitted_cutoff = result.cutoff

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Return predictions from observed historical targets."""
        if params:
            raise ValueError("Forecast model does not accept prediction parameters.")
        return predict_forecast(
            model=self.model,
            use_case=self.use_case,
            history_df=model_input,
            min_history=self.min_history,
            series_ids=self.series_ids,
            fitted_cutoff=self.fitted_cutoff,
        )


def log_forecast(
    use_case: ForecastingUseCase,
    result: ForecastingTrainingResult,
    history_df: pd.DataFrame,
    *,
    config_path: Path,
    tracking_uri: str,
    artifact_dir: Path,
    manifest_path: Path,
    register_model: bool = False,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Log the complete forecast, evaluation and immutable model identity.
    Uses MLflow to track artifacts and metrics.

    Args:
        use_case: Forecasting use case.
        result: Forecasting training result.
        history_df: Historical data.
        config_path: Path to config file.
        tracking_uri: MLflow tracking URI.
        artifact_dir: Directory for artifacts.
        manifest_path: Path to manifest file.
        register_model: Whether to register the model.
        provenance: Data provenance info.
    """
    training = ManifestForecast.from_use_case(
        use_case=use_case,
        min_history=result.min_history,
        series_ids=result.series_ids,
        cutoff=result.cutoff.isoformat(),
    )
    fitted_contract = ManifestForecast.from_use_case(
        use_case=result.use_case,
        min_history=result.min_history,
        series_ids=result.series_ids,
        cutoff=result.cutoff.isoformat(),
    )
    if result.use_case.name != use_case.name or fitted_contract != training:
        raise ValueError("Forecast result does not match the use case contract.")
    model = ForecastPythonModel(use_case, result)
    example_df = history_df.loc[
        history_df[use_case.time_column] <= result.cutoff
    ].copy()
    output_df = model.predict(context=None, model_input=example_df)

    contract = {
        "use_case": {"name": use_case.name},
        "prediction": training.to_dict(),
    }

    with training_run(
        experiment_name=f"{use_case.name}-forecasting",
        run_name=f"{use_case.name}-{result.model_config['model_alias']}-forecast",
        tracking_uri=tracking_uri,
        artifact_dir=artifact_dir,
    ) as tracker:
        tracker.log_context(
            config_file=config_path,
            model_alias=result.model_config["model_alias"],
            split_name="rolling",
            split_metadata={"forecast_cutoff": result.cutoff.isoformat()},
        )
        mlflow.set_tags(tags={"task": "forecasting", "use_case_name": use_case.name})
        mlflow.log_params(params=result.model_config)
        feature_json = json.dumps(
            result.feature_config,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        mlflow.log_params(
            {
                "min_history": result.min_history,
                "forecast_features_sha256": hashlib.sha256(
                    feature_json.encode("utf-8")
                ).hexdigest(),
            }
        )
        numeric_metrics = {
            name: value for name, value in result.metrics.items() if value is not None
        }
        undefined_metrics = sorted(
            name for name, value in result.metrics.items() if value is None
        )
        if undefined_metrics:
            logger.warning(
                "Omitting undefined forecast metrics from MLflow numeric logging: %s",
                ", ".join(undefined_metrics),
            )
        mlflow.log_metrics(metrics=numeric_metrics)
        mlflow.log_dict(dictionary=contract, artifact_file="forecast/contract.json")
        mlflow.log_dict(
            dictionary=result.feature_config, artifact_file="forecast/features.json"
        )
        if provenance is not None:
            mlflow.log_dict(
                dictionary=provenance,
                artifact_file="forecast/data_provenance.json",
            )
        mlflow.log_dict(
            dictionary={"windows": result.window_metrics},
            artifact_file="forecast/window_metrics.json",
        )
        mlflow.log_text(
            text=result.predictions.to_csv(index=False),
            artifact_file="forecast/evaluation.csv",
        )
        mlflow.log_artifact(local_path=str(config_path), artifact_path="config")
        model_info = mlflow.pyfunc.log_model(
            name="forecast",
            python_model=model,
            signature=ModelSignature(
                outputs=infer_signature(example_df, output_df).outputs
            ),
            input_example=example_df,
            metadata={"contract": contract},
        )

        model_name = f"{use_case.name}-forecast-model"
        version = (
            ModelRegistry().register_model(
                model_info=model_info,
                model_name=model_name,
            )
            if register_model
            else None
        )

        manifest = ForecastingManifest(
            run=ManifestRun(run_id=tracker.run_id),
            model=ManifestModel(
                use_case=use_case.name,
                model_name=model_name,
                model_version=int(version.version) if version is not None else None,
                model_reference=LoggedModelReference.from_model_info(model_info),
            ),
            training=training,
        )
        tracker.stage_manifest(
            text=manifest.serialize(),
            path=manifest_path,
        )
