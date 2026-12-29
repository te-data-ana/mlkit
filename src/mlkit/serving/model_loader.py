from dataclasses import dataclass

import mlflow
from mlflow.pyfunc import PyFuncModel
from sklearn.base import BaseEstimator

from mlkit.config import ServingSettings
from mlkit.config.forecasting import ForecastFeatures
from mlkit.tracking import (
    ForecastingManifest,
    LoggedModelReference,
    ModelRegistry,
    TrainingManifest,
)
from mlkit.tracking.manifest import ManifestForecast, ManifestTraining
from mlkit.use_cases import ForecastingUseCase, UseCase


@dataclass
class ModelMetadata:
    model_name: str
    model_alias: str | None
    model_version: int | None
    model_threshold: float | None
    model_reference: LoggedModelReference | None = None


@dataclass
class LoadedModel:
    model: BaseEstimator
    metadata: ModelMetadata
    use_case: UseCase


def load_model(
    use_case: UseCase,
    *,
    tracking_uri: str | None = None,
    model_name: str | None = None,
    model_alias: str | None = None,
    model_version: int | None = None,
    manifest: TrainingManifest | None = None,
    settings: ServingSettings | None = None,
) -> LoadedModel:
    """Load a configured or manifest-identified model and its metadata.

    Args:
        use_case: Explicit use-case contract expected by the selected model.
        tracking_uri: Optional MLflow tracking URI.
        model_name: Optional registered model name.
        model_alias: Optional registered model alias.
        model_version: Optional registered model version number.
        manifest: Optional training manifest identifying an exact model.
        settings: Serving snapshot used for unspecified values.

    Returns:
        Loaded model (trained estimator/pipeline) together with its
        model identity metadata and probability threshold.

    Raises:
        mlflow.exceptions.MlflowException: If the configured model or alias
            cannot be found in the MLflow registry.
        ValueError: If a manifest is combined with explicit model selectors or
            the selected model does not match the use case.
    """
    if manifest is not None and any(
        selector is not None for selector in (model_name, model_alias, model_version)
    ):
        raise ValueError("A model manifest cannot be combined with model selectors.")
    if manifest is not None and manifest.model.use_case != use_case.name:
        raise ValueError(
            f"Training manifest selects use case '{manifest.model.use_case}', but "
            f"'{use_case.name}' was supplied."
        )
    if manifest is not None and manifest.training != ManifestTraining.from_use_case(
        use_case=use_case, threshold=manifest.training.threshold
    ):
        raise ValueError(
            "Training manifest prediction contract does not match the use case."
        )

    settings = settings or ServingSettings()
    tracking_uri = (
        tracking_uri if tracking_uri is not None else settings.mlflow_tracking_uri
    )
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    model_name = model_name if model_name is not None else settings.model_name
    model_alias = model_alias if model_alias is not None else settings.model_alias
    model_version = (
        model_version if model_version is not None else settings.model_version
    )
    if manifest is None and model_name is None:
        raise ValueError(
            "Provide a model manifest or set MODEL_NAME to a registered model name."
        )
    registry = ModelRegistry()
    model_reference = None
    if manifest is not None:
        model_name = manifest.model.model_name
        model_alias = None
        model_version = manifest.model.model_version
        model_threshold = manifest.training.threshold
        model_reference = manifest.model.model_reference
        if model_version is None:
            registry.validate_manifest_identity(manifest)
            model = mlflow.sklearn.load_model(model_reference.model_uri)
        else:
            registered_model = registry.load_registered_model(
                model_name=model_name,
                expected_use_case=use_case,
                model_version=model_version,
                manifest=manifest,
            )
            model = registered_model.model
            model_threshold = registered_model.model_threshold
    else:
        if model_version is not None:
            model_alias = None
        registered_model = registry.load_registered_model(
            model_name=model_name,
            expected_use_case=use_case,
            model_alias=model_alias,
            model_version=model_version,
        )
        model = registered_model.model
        model_version = int(registered_model.model_version.version)
        model_threshold = registered_model.model_threshold

    return LoadedModel(
        model=model,
        metadata=ModelMetadata(
            model_name=model_name,
            model_alias=model_alias,
            model_version=model_version,
            model_threshold=model_threshold,
            model_reference=model_reference,
        ),
        use_case=use_case,
    )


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
