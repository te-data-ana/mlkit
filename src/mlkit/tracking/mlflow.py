from __future__ import annotations

import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.models.model import ModelInfo

from mlkit.config.settings import RuntimeSettings
from mlkit.models.catalog import MODEL_CATALOG
from mlkit.use_cases import UseCase

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from mlkit.config.schemas import TrainingConfig
    from mlkit.training import TrainingResult


def setup_local_experiment(
    experiment_name: str,
    tracking_uri: str | None = None,
    artifact_dir: Path | None = None,
    *,
    settings: RuntimeSettings | None = None,
) -> str:
    """Configure local MLflow tracking and select an experiment.

    Args:
        experiment_name: Name of the experiment to create or activate.
        tracking_uri: Optional MLflow tracking URI. Defaults to the local
            project database.
        artifact_dir: Directory used for experiment artifacts.
        settings: Runtime snapshot used for unspecified tracking/artifact
            locations.

    Returns:
        MLflow experiment identifier.

    Raises:
        MlflowException: If the experiment cannot be created or retrieved.
    """

    if tracking_uri is not None and artifact_dir is not None:
        resolved_tracking_uri = tracking_uri
        resolved_artifact_dir = artifact_dir
    else:
        settings = settings or RuntimeSettings()
        resolved_tracking_uri = (
            tracking_uri if tracking_uri is not None else settings.mlflow_tracking_uri
        )
        resolved_artifact_dir = (
            artifact_dir if artifact_dir is not None else settings.artifact_dir
        )
    resolved_artifact_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(resolved_tracking_uri)

    # create experiment in case it does not exist yet under that name
    try:
        experiment_id = mlflow.create_experiment(
            experiment_name, artifact_location=str(resolved_artifact_dir)
        )
    # otherwise retrieve corresponding ID of existing experiment
    except MlflowException:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        experiment_id = experiment.experiment_id

    # set experiment using its ID
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def log_experiment_result(
    use_case: UseCase,
    result: TrainingResult,
    config: TrainingConfig,
    config_file_path: Path,
    calibration_method: str,
    tune_model: bool,
    register_model: bool,
    promote_model: bool,
) -> ModelInfo:
    """Log training parameters, metrics, artifacts, and the fitted pipeline.

    Args:
        use_case: Use-case contract selected for this training invocation.
        result: Training result containing the fitted pipeline, metrics,
            classifier configuration, and feature metadata.
        config: Training configuration whose settings are logged as parameters.
        config_file_path: Path to the full configuration file artifact.
        calibration_method: Calibration method selected for this run.
        tune_model: Whether hyperparameter tuning was run.
        register_model: Whether the run registers its model.
        promote_model: Whether a registered model is evaluated for promotion.

    Returns:
        MLflow model metadata for the logged scikit-learn model.

    Raises:
        ValueError: If the result threshold conflicts with the use case.
    """
    if use_case.class_selection_strategy == "argmax":
        valid_threshold = result.threshold is None and result.threshold_data == "N/A"
    else:
        valid_threshold = (
            result.threshold is not None
            and math.isfinite(result.threshold)
            and 0 <= result.threshold <= 1
            and result.threshold_data == "validation split"
        )
    if not valid_threshold:
        raise ValueError(
            "Training threshold does not match the class selection strategy."
        )
    logger.info("Logging training parameters and tags to MLflow.")
    # log all parameters required for reproducibility
    seeds = {
        "root_random_state": config.random_state,
        "training_random_state": config.training_seed,
    }
    mlflow.log_params(seeds)
    # log classifier and its hyper-parameters
    mlflow.log_params(result.classifier_config)
    # log use_case tags
    use_case_tags = {
        "use_case_name": use_case.name,
        "target_classes": ",".join(map(str, use_case.target_classes)),
        "calibration": calibration_method,
        "threshold_selection": result.threshold_data,
        "feature_count": len(result.feature_names_out),
        "target_column": use_case.target_column,
    }
    if use_case.time_column is not None:
        use_case_tags["time_column"] = use_case.time_column
    mlflow.set_tags(use_case_tags)
    # log preprocessing hyper-parameters
    mlflow.log_params(
        {
            "imputer_numeric": config.preprocessing.numeric_impute_strategy,
            "imputer_categorical": config.preprocessing.categorical_impute_strategy,
        }
    )
    # log calibration parameters
    calibration_parameters: dict[str, str | int] = {
        "calibration_method": calibration_method,
        "calibration_n_splits": config.calibration.n_splits,
        "calibration_n_bins": config.calibration.n_bins,
    }
    mlflow.log_params(calibration_parameters)
    # log class parameters
    class_parameters: dict[str, str | float | int] = {
        "class_selection_strategy": use_case.class_selection_strategy,
    }
    if result.threshold is not None:
        class_parameters["class_threshold"] = result.threshold
    else:
        class_parameters["class_metric_profile"] = "macro_ovr"
    mlflow.log_params(class_parameters)
    # log invocation parameters
    promotion_enabled = register_model and promote_model
    invocation_parameters: dict[str, bool] = {
        "model_tuning_enabled": tune_model,
        "model_registration_enabled": register_model,
        "model_promotion_enabled": promotion_enabled,
    }
    mlflow.log_params(invocation_parameters)
    # log promotion parameters
    if register_model and promote_model:
        promotion_parameters = {
            f"promotion_weight_{metric}": weight
            for metric, weight in config.promotion.metric_weights.items()
        }
        promotion_parameters["promotion_min_delta"] = config.promotion.min_delta
        mlflow.log_params(promotion_parameters)

    logger.info("Logging evaluation metrics to MLflow: %s.", result.metrics)
    mlflow.log_metrics(result.metrics)
    logger.info("Logging calibration reliability diagram to MLflow.")
    mlflow.log_figure(
        result.calibration_figure,
        artifact_file="calibration/reliability_diagram.png",
    )

    feature_builder = use_case.build_feature_builder()
    feature_builder_type = type(feature_builder)
    feature_builder_trusted_type = (
        f"{feature_builder_type.__module__}.{feature_builder_type.__name__}"
    )

    logger.info("Logging fitted model pipeline to MLflow.")
    model_info = mlflow.sklearn.log_model(
        result.trained_pipeline,
        name="model",
        skops_trusted_types=[
            feature_builder_trusted_type,
            "numpy.dtype",
            "numpy.number",
            "sklearn.compose._column_transformer.make_column_selector",
            "sklearn.calibration._CalibratedClassifier",
            "sklearn.calibration._SigmoidCalibration",
            "sklearn.isotonic.IsotonicRegression",
            "sklearn.tree._tree.Tree",
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        ],
    )
    logger.info("Logged fitted model pipeline at '%s'.", model_info.model_uri)

    logger.info("Logging training configuration artifact '%s'.", config_file_path)
    mlflow.log_artifact(config_file_path, artifact_path="config")
    resolved = asdict(config)
    resolved["effective_seeds"] = {
        "training": config.training_seed,
        "classifier": config.classifier_seed,
    }
    resolved["effective_model"] = result.classifier_config
    resolved["effective_lifecycle"] = {
        "registration_enabled": register_model,
        "promotion_enabled": promotion_enabled,
    }
    if tune_model:
        resolved["search_space"] = MODEL_CATALOG[config.model.classifier][
            "search_space"
        ]
    mlflow.log_dict(
        dictionary=resolved,
        artifact_file="config/resolved_training.json",
    )

    return model_info
