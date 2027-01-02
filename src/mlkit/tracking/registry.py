"""Load registered models and manage model registry operations."""

import logging
import math
from dataclasses import dataclass
from typing import Any

import mlflow
from mlflow import MlflowClient, MlflowException
from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion
from mlflow.models.model import ModelInfo
from sklearn.base import BaseEstimator

from mlkit.tracking.manifest import (
    ManifestTraining,
    TrainingManifest,
    target_values_snapshot,
)
from mlkit.tracking.mlflow import serialize_target_values
from mlkit.use_cases import UseCase

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegisteredModel:
    """Loaded registry artifact (model/version) along with class threshold."""

    model: BaseEstimator
    model_version: ModelVersion
    model_threshold: float | None


class ModelRegistry:
    def __init__(self) -> None:
        """Initialize a registry client using the active MLflow tracking URI."""
        self.client = MlflowClient()

    def register_model(self, model_info: ModelInfo, model_name: str) -> ModelVersion:
        """Register a logged model artifact under a registry name.

        Args:
            model_info: Metadata for the logged MLflow model artifact.
            model_name: Name under which to register the model.

        Returns:
            The newly created MLflow model version.
        """
        try:
            logger.info(
                "Registering model '%s' from URI '%s'.",
                model_name,
                model_info.model_uri,
            )
            version = mlflow.register_model(
                model_uri=model_info.model_uri,
                name=model_name,
            )
            logger.info(
                "Model '%s' registered as version %s.",
                model_name,
                version.version,
            )
            return version
        except Exception:
            logger.exception(
                "Failed to register model '%s' from '%s'.",
                model_name,
                model_info.model_uri,
            )
            raise

    def set_alias(self, model_name: str, model_alias: str, model_version: int) -> None:
        """Assign an alias to a registered model version.

        Args:
            model_name: Registered model name.
            model_alias: Alias to assign.
            model_version: Model version receiving the alias.
        """
        try:
            logger.info(
                "Setting alias '%s' for model '%s' to version %s.",
                model_alias,
                model_name,
                model_version,
            )
            self.client.set_registered_model_alias(
                name=model_name,
                alias=model_alias,
                version=model_version,
            )
        except Exception:
            logger.exception(
                "Failed to set alias '%s' for model '%s' to version %s.",
                model_alias,
                model_name,
                model_version,
            )
            raise

    def get_model_version(self, model_name: str, model_version: int) -> ModelVersion:
        """Retrieve a registered model version by name and version number.

        Args:
            model_name: Registered model name.
            model_version: Registered model version number.

        Returns:
            The matching MLflow model version.
        """
        return self.client.get_model_version(
            name=model_name,
            version=str(model_version),
        )

    def get_model_version_by_alias(
        self, model_name: str, model_alias: str
    ) -> ModelVersion:
        """Retrieve a registered model version by model name and alias.

        Args:
            model_name: Registered model name.
            model_alias: Alias identifying the desired version.

        Returns:
            The model version currently assigned to the alias.
        """
        try:
            logger.info(
                "Looking up model version for model '%s' with alias '%s'.",
                model_name,
                model_alias,
            )
            return self.client.get_model_version_by_alias(
                name=model_name,
                alias=model_alias,
            )
        except MlflowException:
            logger.warning(
                "No model version found for '%s' with alias '%s'.",
                model_name,
                model_alias,
            )
            raise

    def update_model_description(
        self, model_name: str, model_version: int, description: str
    ) -> ModelVersion:
        """Update the description of a registered model version.

        Args:
            model_name: Registered model name.
            model_version: Registered model version number.
            description: New description text.

        Returns:
            The MLflow model version with updated description.
        """
        return self.client.update_model_version(
            name=model_name, version=str(model_version), description=description
        )

    def get_metrics_by_alias(
        self, model_name: str, model_alias: str
    ) -> dict[str, float]:
        """Retrieve all logged metrics for the run associated with an alias.

        Args:
            model_name: Registered model name.
            model_alias: Alias identifying the model version and run.

        Returns:
            The metric names and values logged by the model's training run.
        """
        version = self.get_model_version_by_alias(
            model_name=model_name,
            model_alias=model_alias,
        )
        run = self.client.get_run(run_id=version.run_id)
        return {name: float(value) for name, value in run.data.metrics.items()}

    def load_model_by_version(
        self, model_name: str, model_version: int
    ) -> BaseEstimator:
        """Load a trained model pipeline from an immutable registry version.

        Args:
            model_name: Registered model name.
            model_version: Exact registered version number.

        Returns:
            Trained model pipeline from the registry.
        """
        try:
            logger.info("Loading model '%s' version %s.", model_name, model_version)
            model = mlflow.sklearn.load_model(f"models:/{model_name}/{model_version}")
            logger.info(
                "Model '%s' version %s loaded successfully.",
                model_name,
                model_version,
            )
            return model
        except Exception:
            logger.exception(
                "Failed to load model '%s' version %s.",
                model_name,
                model_version,
            )
            raise

    def _validate_run_contract(
        self,
        run: Run,
        *,
        use_case: str,
        task: str,
        target_column: str,
        target_values: dict[str, Any],
    ) -> None:
        """Check that the run's recorded prediction contract matches expectations.

        Args:
            run: MLflow run to inspect.
            use_case: Expected use-case name.
            task: Expected prediction task.
            target_column: Expected target column.
            target_values: Expected target value specification.

        Raises:
            ValueError: If required tags are missing or do not match.
        """
        run_id = run.info.run_id
        recorded_use_case = run.data.tags.get("use_case_name")
        if not recorded_use_case:
            raise ValueError(f"MLflow run '{run_id}' does not record a use-case name.")
        if recorded_use_case != use_case:
            raise ValueError(
                f"MLflow run '{run_id}' was trained for use case "
                f"'{recorded_use_case}', not selected use case '{use_case}'."
            )
        if (
            run.data.tags.get("task") != task
            or run.data.tags.get("target_column") != target_column
            or run.data.tags.get("target_values")
            != serialize_target_values(target_values)
        ):
            raise ValueError(
                "Run prediction metadata does not match expected contract."
            )

    @staticmethod
    def _validate_class_count(run: Run, expected_count: int) -> None:
        """Check the class count recorded on an MLflow run.

        Args:
            run: Run containing classification metadata.
            expected_count: Required number of target classes.

        Raises:
            ValueError: If the recorded count is missing, invalid, or different.
        """
        try:
            count = int(run.data.tags["num_classes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Run has invalid class count metadata.") from exc
        if count != expected_count:
            raise ValueError("Run has incompatible class count metadata.")

    def validate_manifest_identity(self, manifest: TrainingManifest) -> None:
        """Verify that the logged model, run, and prediction contract agree.

        Args:
            manifest: Manifest identifying the model, run, and contract.

        Raises:
            ValueError: If the logged model or run conflicts with the manifest.
        """
        run = self.client.get_run(manifest.run.run_id)
        self._validate_manifest_identity(manifest, run)

    def _validate_manifest_identity(
        self, manifest: TrainingManifest, run: Run
    ) -> float | None:
        """Check logged model identity and run metadata against a manifest.

        Args:
            manifest: Expected model and prediction contract.
            run: MLflow run associated with the manifest.

        Returns:
            Classification threshold, or None when no threshold applies.

        Raises:
            ValueError: If logged model or run metadata does not match.
        """
        reference = manifest.model.model_reference
        logged_model = self.client.get_logged_model(reference.model_uuid)
        if (
            logged_model.source_run_id != manifest.run.run_id
            or logged_model.model_uri != reference.model_uri
        ):
            raise ValueError("Logged model does not match the training manifest.")
        self._validate_run_contract(
            run,
            use_case=manifest.model.use_case,
            task=manifest.training.task,
            target_column=manifest.training.target_column,
            target_values=manifest.training.target_values,
        )
        if manifest.training.task == "classification":
            self._validate_class_count(
                run=run,
                expected_count=len(manifest.training.target_values["classes"]),
            )
            if (
                run.data.params.get("class_selection_strategy")
                != manifest.training.class_selection_strategy
            ):
                raise ValueError(
                    "Run prediction metadata does not match the training manifest."
                )
        recorded_threshold = run.data.params.get("class_threshold")
        if manifest.training.threshold is None:
            if recorded_threshold is not None:
                raise ValueError("Run threshold does not match the training manifest.")
            return None
        else:
            try:
                threshold = float(recorded_threshold)
            except (TypeError, ValueError) as exc:
                raise ValueError("Run has an invalid prediction threshold.") from exc
            if not math.isfinite(threshold) or threshold != manifest.training.threshold:
                raise ValueError("Run threshold does not match the training manifest.")
            return threshold

    def get_comparable_metrics(
        self,
        run_id: str,
        expected_use_case: UseCase,
        split_name: str,
        split_metadata: dict[str, Any],
    ) -> dict[str, float]:
        """Validate a champion run's comparison contract and return its metrics.

        Args:
            run_id: Run associated with the resolved champion version.
            expected_use_case: Candidate use-case contract.
            split_name: Candidate split name.
            split_metadata: Candidate split parameters as logged to MLflow.

        Returns:
            Metrics from the validated champion run.

        Raises:
            ValueError: If run, evaluation, or split metadata is incompatible.
        """
        run = self.client.get_run(run_id=run_id)
        self._validate_run_contract(
            run,
            use_case=expected_use_case.name,
            task=expected_use_case.task,
            target_column=expected_use_case.target_column,
            target_values=target_values_snapshot(expected_use_case),
        )
        if expected_use_case.task == "classification":
            self._validate_class_count(run, len(expected_use_case.class_labels))
        if run.data.tags.get("split_name") != split_name or any(
            run.data.params.get(key) != str(value)
            for key, value in split_metadata.items()
        ):
            raise ValueError("Champion model has incompatible split metadata.")
        return {name: float(value) for name, value in run.data.metrics.items()}

    def load_registered_model(
        self,
        model_name: str,
        expected_use_case: UseCase,
        model_alias: str | None = None,
        model_version: int | None = None,
        *,
        manifest: TrainingManifest | None = None,
    ) -> RegisteredModel:
        """Load a registry model and threshold with one version/run resolution.

        Args:
            model_name: Registered model name.
            expected_use_case: Use-case contract selected by the caller.
            model_alias: Alias identifying the desired version.
            model_version: Exact registered version number.
            manifest: Optional exact-model contract to validate before loading.

        Returns:
            Loaded estimator, its registry model version, and class threshold.

        Raises:
            ValueError: If exactly one of alias or version is not supplied.
            ValueError: If the run has no use-case parameter or it does not
                match the selected use case.
        """
        if (model_alias is None) == (model_version is None):
            raise ValueError("Provide exactly one model alias or version.")

        model_version_object = (
            self.get_model_version_by_alias(
                model_name=model_name, model_alias=model_alias
            )
            if model_alias is not None
            else self.get_model_version(
                model_name=model_name, model_version=model_version
            )
        )
        resolved_version = int(model_version_object.version)
        if manifest is not None:
            reference = manifest.model.model_reference
            if (
                model_name != manifest.model.model_name
                or resolved_version != manifest.model.model_version
                or model_version_object.run_id != manifest.run.run_id
                or model_version_object.source != reference.model_uri
                or (
                    model_version_object.model_id is not None
                    and model_version_object.model_id != reference.model_uuid
                )
            ):
                raise ValueError(
                    "Registered model does not match the training manifest."
                )
            if (
                manifest.model.use_case != expected_use_case.name
                or manifest.training
                != ManifestTraining.from_use_case(
                    use_case=expected_use_case,
                    threshold=manifest.training.threshold,
                )
            ):
                raise ValueError("Training manifest does not match the use case.")
        run = self.client.get_run(run_id=model_version_object.run_id)
        if manifest is not None:
            threshold = self._validate_manifest_identity(manifest, run)
        else:
            self._validate_run_contract(
                run,
                use_case=expected_use_case.name,
                task=expected_use_case.task,
                target_column=expected_use_case.target_column,
                target_values=target_values_snapshot(expected_use_case),
            )
        strategy = run.data.params.get("class_selection_strategy")
        if strategy != expected_use_case.class_selection_strategy:
            raise ValueError(
                "Registered model class selection strategy is missing or "
                "incompatible with the selected use case."
            )
        if expected_use_case.task == "regression":
            if "class_threshold" in run.data.params:
                raise ValueError("Regression model must not declare a threshold.")
            threshold = None
        elif strategy == "argmax":
            if "class_threshold" in run.data.params:
                raise ValueError("Registered model has invalid multiclass metadata.")
            if manifest is None:
                self._validate_class_count(run, len(expected_use_case.class_labels))
            threshold = None
        else:
            if manifest is None:
                try:
                    threshold = float(run.data.params["class_threshold"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        "Registered model has an invalid threshold."
                    ) from exc
            if (
                threshold is None
                or not math.isfinite(threshold)
                or not 0 <= threshold <= 1
            ):
                raise ValueError("Registered model has an invalid threshold.")
        model = self.load_model_by_version(
            model_name=model_name,
            model_version=resolved_version,
        )
        logger.info(
            "Loaded model '%s' version %s with threshold %s.",
            model_name,
            resolved_version,
            threshold,
        )
        return RegisteredModel(
            model=model,
            model_version=model_version_object,
            model_threshold=threshold,
        )

    def get_champion_version(self, model_name: str) -> ModelVersion | None:
        """Return the model version assigned to ``champion`` if available.

        Args:
            model_name: Registered model name.

        Returns:
            Champion model version, or ``None`` when the alias is unavailable.
        """
        try:
            champion = self.get_model_version_by_alias(
                model_name=model_name,
                model_alias="champion",
            )
            logger.info(
                "Champion model for '%s' is version %s.", model_name, champion.version
            )
            return champion
        except MlflowException:
            logger.warning("No champion alias exists for model '%s'.", model_name)
            return None
