"""Track training runs and publish their MLflow artifacts and manifests."""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlflow
import mlflow.sklearn
import pandas as pd
from matplotlib import pyplot as plt
from mlflow.exceptions import MlflowException
from mlflow.models.model import ModelInfo
from sklearn.base import BaseEstimator

from mlkit.config.schemas import TrainingConfig
from mlkit.config.settings import RuntimeSettings
from mlkit.evaluation.feature_importance import shap_beeswarm
from mlkit.models.catalog import MODEL_CATALOG
from mlkit.tracking.manifest import target_values_snapshot
from mlkit.tracking.model_card import ModelCardBuilder, ModelCardContext
from mlkit.tracking.target_transform import target_transform_facts
from mlkit.training.features import select_feature_columns
from mlkit.use_cases import UseCase

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from mlkit.config.schemas import TrainingConfig
    from mlkit.training import TrainingResult
    from mlkit.tuning.training import TuningResult


def serialize_target_values(target_values: dict[str, Any]) -> str:
    """Serialize a target contract consistently for MLflow tags.

    Args:
        target_values: JSON-compatible target contract.

    Returns:
        Canonical compact JSON.
    """
    return json.dumps(target_values, sort_keys=True, separators=(",", ":"))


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


class TrainingTracker:
    """Track one training run and publish its optional scoring manifest."""

    def __init__(self, run_id: str, run_name: str, start_time: int) -> None:
        """Initialize tracking metadata for a training run.

        Args:
            run_id: MLflow run identifier.
            run_name: Human-readable run name.
            start_time: Run start time in milliseconds since the Unix epoch.
        """
        self.run_id = run_id
        self.run_name = run_name
        self.run_start = datetime.fromtimestamp(start_time / 1000, tz=UTC).isoformat(
            timespec="seconds"
        )
        self._manifest_path: Path | None = None
        self._manifest_text: str | None = None

    def log_context(
        self,
        *,
        config_file: str | Path,
        model_alias: str,
        split_name: str,
        split_metadata: dict[str, Any],
    ) -> None:
        """Log invocation, version-control provenance, and split metadata.

        Args:
            config_file: Configuration file used for training.
            model_alias: Model catalog alias.
            split_name: Name of the selected data split.
            split_metadata: Split parameters to log.
        """
        mlflow.set_tags(
            {
                "config_file": str(config_file),
                "run_name": self.run_name,
                "model_alias": model_alias,
                "split_name": split_name,
            }
        )
        try:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parents[3],
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            logger.warning("Unable to resolve Git revision for the run: %s", exc)
        else:
            mlflow.set_tag("git_commit", revision)
        for env_name, tag_name in (
            ("DVC_EXP_NAME", "dvc_experiment_name"),
            ("DVC_EXP_REV", "dvc_experiment_revision"),
        ):
            if env_value := os.environ.get(env_name):
                mlflow.set_tag(tag_name, env_value)
        mlflow.log_params(split_metadata)
        logger.info("Logged split metadata to MLflow: %s.", split_metadata)

    def log_tuning(self, result: TuningResult, n_jobs: int) -> None:
        """Log the outcome of hyperparameter tuning.

        Args:
            result: Tuning metrics, selected parameters, and trial metadata.
            n_jobs: Number of workers used for tuning.
        """
        mlflow.log_params(
            {
                "tuning_n_trials": result.n_trials,
                "tuning_n_splits": result.n_splits,
                "tuning_n_jobs": n_jobs,
                "tuning_metric": result.metric,
                "tuning_best_params": json.dumps(result.best_params, sort_keys=True),
            }
        )
        mlflow.log_metric(f"tuning_cv_{result.metric}", result.best_score)
        if result.early_stopping_best_iterations is not None:
            mlflow.log_param(
                "tuning_early_stopping_best_iterations",
                json.dumps(result.early_stopping_best_iterations),
            )

    def log_documentation(
        self,
        *,
        use_case: UseCase,
        config: TrainingConfig,
        result: TrainingResult,
        split_metadata: dict[str, Any],
        model_info: ModelInfo,
        model_name: str,
        model_version: int | None,
        promotion_decision: dict[str, Any],
        # manifest_path: Path | None,
    ) -> str:
        """Log the model card and its source facts.

        Args:
            use_case: Training use-case contract.
            config: Training configuration.
            result: Fitted model and evaluation results.
            split_metadata: Metadata describing the training split.
            model_info: MLflow information for the logged model.
            model_name: Registered model name.
            model_version: Registered version, if one was created.
            promotion_decision: Model promotion outcome and supporting facts.

        Returns:
            The rendered model card.
        """
        context = ModelCardContext(
            use_case=use_case,
            result=result,
            split_metadata=split_metadata,
            run_id=self.run_id,
            run_name=self.run_name,
            run_start=self.run_start,
            model_uri=model_info.model_uri,
            model_name=model_name,
            model_version=model_version,
            promotion_decision=promotion_decision,
        )
        mlflow.log_dict(
            dictionary={
                "run": {
                    "id": self.run_id,
                    "name": self.run_name,
                    "start": self.run_start,
                },
                "model": {
                    "name": model_name,
                    "version": model_version,
                    "uri": model_info.model_uri,
                    "use_case": use_case.name,
                    "description": use_case.description,
                },
                "data": {
                    "target_column": use_case.target_column,
                    "time_column": use_case.time_column,
                    "split_metadata": split_metadata,
                },
                "training": {
                    "task": use_case.task,
                    "model": result.model_config,
                    **(
                        {"early_stopping": result.early_stopping}
                        if result.early_stopping is not None
                        else {}
                    ),
                    **(
                        {
                            "target_transform": target_transform_facts(
                                config.target_transform
                            )
                        }
                        if use_case.task == "regression"
                        else {}
                    ),
                    **(
                        {
                            "target_classes": list(use_case.class_labels),
                            "class_selection_strategy": use_case.class_selection_strategy,
                            "threshold": result.threshold,
                            "threshold_data": result.threshold_data,
                        }
                        if use_case.task == "classification"
                        else {}
                    ),
                    "feature_names_in": result.feature_names_in,
                    "feature_names_out": result.feature_names_out,
                },
                "evaluation": {"metrics": result.metrics},
                "lifecycle": {
                    "registration_enabled": config.register_model,
                    "promotion_enabled": config.register_model
                    and config.promotion.enabled,
                    "promotion_decision": promotion_decision,
                },
            },
            artifact_file="documentation/training_facts.json",
        )
        model_card = ModelCardBuilder().build(config=config, context=context)
        mlflow.log_text(text=model_card, artifact_file="documentation/model_card.md")
        # if manifest_path is not None:
        #     manifest = TrainingManifest(
        #         run=ManifestRun(run_id=self.run_id),
        #         model=ManifestModel(
        #             use_case=use_case.name,
        #             model_name=model_name,
        #             model_version=model_version,
        #             model_reference=LoggedModelReference.from_model_info(model_info),
        #         ),
        #         training=ManifestTraining.from_use_case(
        #             use_case=use_case,
        #             threshold=result.threshold,
        #         ),
        #     )
        #     text = manifest.serialize()
        #     mlflow.log_text(text=text, artifact_file=f"manifest/{manifest_path.name}")
        #     self._manifest_path = manifest_path
        #     self._manifest_text = text
        return model_card

    def publish_manifest(self) -> None:
        """Atomically publish the prepared manifest after successful finalization."""
        if self._manifest_path is None or self._manifest_text is None:
            return
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self._manifest_path.parent, delete=False
            ) as output:
                temporary_path = Path(output.name)
                output.write(self._manifest_text)
            os.replace(temporary_path, self._manifest_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def stage_manifest(self, text: str, path: Path) -> None:
        """Log a manifest and publish it locally only after the run succeeds.

        Args:
            text: Serialized manifest.
            path: Local destination after successful run finalization.
        """
        mlflow.log_text(text, artifact_file=f"manifest/{path.name}")
        self._manifest_path = path
        self._manifest_text = text


@contextmanager
def training_run(
    experiment_name: str,
    run_name: str,
    tracking_uri: str,
    artifact_dir: Path,
) -> Generator[TrainingTracker, None, None]:
    """Manage a training run and publish its manifest only after it finishes.

    Args:
        experiment_name: MLflow experiment name.
        run_name: Name for the new run.
        tracking_uri: MLflow tracking server or database URI.
        artifact_dir: Local artifact directory for the experiment.

    Yields:
        Tracker for logging run metadata and staging a manifest.
    """
    experiment_id = setup_local_experiment(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        artifact_dir=artifact_dir,
    )
    experiment = mlflow.get_experiment(experiment_id)
    logger.info(
        "MLflow experiment '%s' initialized with id '%s'.",
        experiment_name,
        experiment_id,
    )
    logger.info("Tracking URI: %s", mlflow.get_tracking_uri())
    logger.info("MLflow artifact location: %s", experiment.artifact_location)
    logger.info(
        "Starting MLflow run '%s' in experiment '%s'.", run_name, experiment_name
    )
    run = mlflow.start_run(experiment_id=experiment_id, run_name=run_name)
    tracker = TrainingTracker(
        run_id=run.info.run_id,
        run_name=run_name,
        start_time=run.info.start_time,
    )
    logger.info("Started MLflow run '%s'.", tracker.run_id)
    try:
        yield tracker
    except BaseException:
        try:
            mlflow.end_run(status="FAILED")
        except Exception:
            logger.exception("Could not end failed training run '%s'.", tracker.run_id)
            _mark_run_failed(tracker.run_id)
        raise
    try:
        mlflow.end_run(status="FINISHED")
        tracker.publish_manifest()
    except Exception:
        _mark_run_failed(tracker.run_id)
        raise


def _mark_run_failed(run_id: str) -> None:
    try:
        mlflow.MlflowClient().set_terminated(run_id, status="FAILED")
    except Exception:
        logger.exception("Could not mark run '%s' as failed.", run_id)


def log_experiment_result(
    use_case: UseCase,
    result: TrainingResult,
    config: TrainingConfig,
    config_file_path: Path,
) -> ModelInfo:
    """Log training parameters, metrics, artifacts, and the fitted pipeline.

    Args:
        use_case: Use-case contract selected for this training invocation.
        result: Training result containing the fitted pipeline, metrics,
            model configuration, and feature metadata.
        config: Training configuration whose settings are logged as parameters.
        config_file_path: Path to the full configuration file artifact.

    Returns:
        MLflow model metadata for the logged scikit-learn model.

    Raises:
        ValueError: If the result threshold conflicts with the use case.
    """
    calibration_method = config.calibration.method
    tune_model = config.tuning.enabled
    register_model = config.register_model
    promote_model = config.promotion.enabled
    if use_case.task == "regression" or use_case.class_selection_strategy == "argmax":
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
    # log model and its hyper-parameters
    mlflow.log_params(result.model_config)
    if result.early_stopping is not None:
        mlflow.log_param("lightgbm_early_stopping", json.dumps(result.early_stopping))
    # log use_case tags
    use_case_tags = {
        "use_case_name": use_case.name,
        "task": use_case.task,
        "target_column": use_case.target_column,
        "target_values": serialize_target_values(target_values_snapshot(use_case)),
        "calibration": calibration_method,
        "threshold_selection": result.threshold_data,
    }
    if use_case.task == "classification":
        use_case_tags["num_classes"] = str(len(use_case.class_labels))
    if use_case.time_column is not None:
        use_case_tags["time_column"] = use_case.time_column
    mlflow.set_tags(use_case_tags)
    # log target transform if regression
    if use_case.task == "regression":
        mlflow.log_params(
            {
                f"target_transform_{name}": value
                for name, value in target_transform_facts(
                    config.target_transform
                ).items()
            }
        )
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
    if use_case.task == "classification":
        class_parameters: dict[str, str | float | int] = {
            "class_selection_strategy": use_case.class_selection_strategy,
        }
        if result.threshold is not None:
            class_parameters["class_threshold"] = result.threshold
        mlflow.log_params(class_parameters)
    # log invocation parameters
    feature_selection = config.feature_selection.enabled
    promotion_enabled = register_model and promote_model
    invocation_parameters: dict[str, bool] = {
        "model_tuning_enabled": tune_model,
        "feature_selection_enabled": feature_selection,
        "model_registration_enabled": register_model,
        "model_promotion_enabled": promotion_enabled,
    }
    mlflow.log_params(invocation_parameters)
    if feature_selection:
        selection = result.feature_selection
        if selection is None or result.fold_importances is None:
            raise ValueError("Enabled feature selection has no recorded results.")
        mlflow.log_dict(
            {
                "selected": list(selection.selected),
                "dropped": list(selection.dropped),
                "excluded_not_shared": list(result.excluded_features),
                "threshold": selection.threshold,
                "scorer": result.fold_importances[0].scorer,
                "aggregate": selection.importances.to_dict(orient="records"),
                "folds": [
                    {
                        "fold": item.fold,
                        "importances": item.importances.to_dict(orient="records"),
                    }
                    for item in result.fold_importances
                ],
            },
            "feature_selection/importances.json",
        )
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
    if result.calibration_figure is not None:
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
    trusted_types = [
        feature_builder_trusted_type,
        "numpy.dtype",
        "numpy.number",
        "sklearn.compose._column_transformer.make_column_selector",
        "sklearn.calibration._CalibratedClassifier",
        "sklearn.calibration._SigmoidCalibration",
        "sklearn.isotonic.IsotonicRegression",
        "sklearn.tree._tree.Tree",
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    ]
    if feature_selection:
        trusted_types.append("mlkit.training.features._SelectedPreprocessor")
    if config.target_transform.name != "none":
        trusted_types.append("mlkit.models.target_transform.TargetTransformer")
    if config.model.model_alias == "lgbm":
        trusted_types.extend(
            [
                "collections.OrderedDict",
                "lightgbm.basic.Booster",
                "lightgbm.sklearn.LGBMClassifier",
                "lightgbm.sklearn.LGBMRegressor",
            ]
        )
        if config.model.early_stopping.enabled:
            trusted_types.append("mlkit.training.early_stopping.EarlyStoppingPipeline")
    model_info = mlflow.sklearn.log_model(
        result.trained_pipeline,
        name="model",
        skops_trusted_types=trusted_types,
    )
    logger.info("Logged fitted model pipeline at '%s'.", model_info.model_uri)

    logger.info("Logging training configuration artifact '%s'.", config_file_path)
    mlflow.log_artifact(config_file_path, artifact_path="config")
    resolved = asdict(config)
    resolved["effective_seeds"] = {
        "training": config.training_seed,
        "model": config.model_seed,
    }
    resolved["effective_model"] = result.model_config
    resolved["effective_lifecycle"] = {
        "registration_enabled": register_model,
        "promotion_enabled": promotion_enabled,
    }
    if tune_model:
        resolved["search_space"] = MODEL_CATALOG[config.model.model_alias][
            use_case.task
        ]["search_space"]
    mlflow.log_dict(
        dictionary=resolved,
        artifact_file="config/resolved_training.json",
    )

    return model_info


def log_shap_plots(
    model: BaseEstimator,
    fit_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    use_case: UseCase,
    config: TrainingConfig,
) -> None:
    """Log bounded class and fold SHAP plots without failing training.
    Failures are recorded but do not stop training.

    Args:
        model: Trained model.
        fit_df: Training data.
        validation_df: Validation data.
        use_case: Use case info.
        config: Training config.

    Returns:
        None
    """
    logger = logging.getLogger(__name__)
    failures: list[str] = []
    labels = (
        (None,)
        if use_case.task == "regression"
        else (
            use_case.class_labels[1:]
            if len(use_case.class_labels) == 2
            else use_case.class_labels
        )
    )
    try:
        background = select_feature_columns(
            fit_df, use_case.feature_columns, data_name="Training"
        )
        validation = select_feature_columns(
            validation_df, use_case.feature_columns, data_name="Validation"
        )
        for label in labels:
            plots = []
            try:
                plots = shap_beeswarm(
                    model,
                    background,
                    validation,
                    class_label=label,
                    max_background=config.shap.max_background,
                    max_samples=config.shap.max_samples,
                    max_display=config.shap.max_display,
                    random_state=config.training_seed,
                )
                for plot in plots:
                    fold = "model" if plot.fold is None else f"fold_{plot.fold}"
                    name = "regression" if label is None else f"class_{label}"
                    mlflow.log_figure(plot.figure, f"shap/{name}_{fold}.png")
            except Exception:
                logger.exception(
                    "SHAP generation or logging failed for class %s.", label
                )
                failures.append(f"class {label}")
            finally:
                for plot in plots:
                    plt.close(plot.figure)
    except Exception:
        logger.exception("Preparing SHAP input failed.")
        failures.append("input preparation")
    try:
        mlflow.set_tag("shap_status", "failed" if failures else "complete")
        if failures:
            mlflow.log_dict({"failed": failures}, "shap/failures.json")
    except Exception:
        logger.exception("Unable to record SHAP diagnostic status in MLflow.")
