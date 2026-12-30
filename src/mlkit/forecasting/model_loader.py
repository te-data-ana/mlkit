"""Load the exact MLflow forecast referenced by a prediction manifest."""

import mlflow
from mlflow.pyfunc import PyFuncModel

from mlkit.config.forecasting import ForecastFeatures
from mlkit.tracking.manifest import ForecastingManifest, ManifestForecast
from mlkit.use_cases import ForecastingUseCase


def load_forecast_model(
    use_case: ForecastingUseCase,
    *,
    manifest: ForecastingManifest,
) -> PyFuncModel:
    """Load an exact logged forecast after validating its recorded identity.

    The caller must configure the MLflow tracking URI before calling.

    Args:
        use_case: Forecasting contract expected by the caller.
        manifest: Exact model identity and fitted forecasting contract.

    Returns:
        The loaded MLflow pyfunc model.

    Raises:
        ValueError: If the use case, model identity, or prediction contract differs.
    """
    if manifest.model.use_case != use_case.name:
        raise ValueError("Forecast manifest does not match the use case.")
    expected = ManifestForecast.from_use_case(
        use_case=use_case,
        min_history=manifest.training.min_history,
        series_ids=manifest.training.series_ids,
        cutoff=manifest.training.cutoff,
        features=ForecastFeatures(fourier=list(manifest.training.fourier)),
    )
    if manifest.training != expected:
        raise ValueError("Forecast manifest does not match the use case contract.")

    client = mlflow.MlflowClient()
    model_reference = manifest.model.model_reference
    logged_model = client.get_logged_model(model_reference.model_uuid)
    if logged_model.source_run_id != manifest.run.run_id:
        raise ValueError("Forecast manifest does not match the logged model run.")

    if manifest.model.model_version is not None:
        version = client.get_model_version(
            name=manifest.model.model_name,
            version=str(manifest.model.model_version),
        )
        if (
            version.run_id != manifest.run.run_id
            or version.source != model_reference.model_uri
            or (
                version.model_id is not None
                and version.model_id != model_reference.model_uuid
            )
        ):
            raise ValueError("Registered forecast model does not match the manifest.")

    model = mlflow.pyfunc.load_model(model_uri=model_reference.model_uri)
    metadata = model.metadata.metadata
    contract = metadata.get("contract") if isinstance(metadata, dict) else None
    payload = manifest.to_dict()
    if (
        not isinstance(contract, dict)
        or contract.get("prediction") != payload["prediction"]
        or not isinstance(contract.get("use_case"), dict)
        or contract["use_case"].get("name") != payload["use_case"]
    ):
        raise ValueError(
            "Forecast manifest does not match the model prediction contract."
        )

    return model
