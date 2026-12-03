import json
import logging
import os
import subprocess
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import mlflow

from mlkit.config import (
    configure_logging,
    load_config,
)
from mlkit.config.settings import RuntimeSettings
from mlkit.data.splitting import load_and_validate_training_splits, load_split_metadata
from mlkit.tracking import (
    LoggedModelReference,
    ModelCardBuilder,
    ModelRegistry,
    PromotionService,
    TrainingManifest,
    log_experiment_result,
    log_model_card,
    log_shap_plots,
    setup_local_experiment,
)
from mlkit.tracking.manifest import (
    ManifestData,
    ManifestEvaluation,
    ManifestLifecycle,
    ManifestModel,
    ManifestRun,
    ManifestTraining,
)
from mlkit.training import (
    TrainingResult,
    optimize_hyperparameters,
    train_model,
)
from mlkit.use_cases import get_use_case


def run_training_job(
    config_file: str | Path,
    *,
    split_dir: Path | None = None,
    tracking_uri: str | None = None,
    artifact_dir: Path | None = None,
    calibration_method: str | None = None,
    n_jobs: int | None = None,
    tune_model: bool | None = None,
    select_features: bool | None = None,
    register_model: bool | None = None,
    promote_model: bool | None = None,
    write_manifest: bool = True,
    settings: RuntimeSettings | None = None,
    random_state: int | None = None,
    training_random_state: int | Literal["inherit"] | None = None,
    classifier_random_state: int | Literal["inherit"] | None = None,
) -> TrainingResult:
    """Run the configured training, tracking, registration, and promotion flow.

    Args:
        config_file: Path to the experiment configuration YAML.
        split_dir: Directory containing the prepared split files.
        tracking_uri: Optional MLflow tracking URI.
        artifact_dir: Directory used for training artifacts.
        calibration_method: Optional calibration method override.
            Options are "none", "sigmoid", or "isotonic".
        n_jobs: Optional CPU job budget override.
        tune_model: Optional tuning override.
        select_features: Optional transformed feature selection override.
        register_model: Optional registration override.
        promote_model: Optional promotion override.
        write_manifest: Boolean flag for writing manifest JSON file, which
            contains experiment details like run and registered model version
            (default: True).
        settings: Runtime snapshot used for unspecified directories and
            tracking locations.
        random_state: Optional root seed overriding the training config.
        training_random_state: Tuning/CV seed override or ``inherit``.
        classifier_random_state: Classifier seed override or ``inherit``.

    Returns:
        TrainingResult containing the fitted pipeline, metrics, classifier
        configuration, feature names, and selected threshold.

    Raises:
        FileNotFoundError: If the configuration, split metadata, or training
            data file is not found.
        pydantic.ValidationError: If a training record violates its schema.
        TypeError: If run-time boolean options are not booleans.
        ValueError: If a run-time training option, classifier, or promotion
            operation is invalid.

    Side Effects:
        Logs an MLflow run and, when enabled, registers an immutable model
        version. The ``champion`` alias changes only after successful promotion.
    """

    # Load and establish all required configurations
    configure_logging()
    logger = logging.getLogger(__name__)

    settings = settings or RuntimeSettings()
    resolved_split_dir = (
        split_dir if split_dir is not None else settings.data_dir / "splits"
    )
    resolved_artifact_dir = (
        artifact_dir if artifact_dir is not None else settings.artifact_dir
    )
    resolved_tracking_uri = (
        tracking_uri if tracking_uri is not None else settings.mlflow_tracking_uri
    )

    try:
        config, config_file_path = load_config(file=config_file)
        config = replace(
            config,
            random_state=config.random_state if random_state is None else random_state,
            n_jobs=config.n_jobs if n_jobs is None else n_jobs,
            register_model=(
                config.register_model if register_model is None else register_model
            ),
            seed_overrides=replace(
                config.seed_overrides,
                training=(
                    config.seed_overrides.training
                    if training_random_state is None
                    else None
                    if training_random_state == "inherit"
                    else training_random_state
                ),
                classifier=(
                    config.seed_overrides.classifier
                    if classifier_random_state is None
                    else None
                    if classifier_random_state == "inherit"
                    else classifier_random_state
                ),
            ),
            tuning=replace(
                config.tuning,
                enabled=config.tuning.enabled if tune_model is None else tune_model,
            ),
            feature_selection=replace(
                config.feature_selection,
                enabled=(
                    config.feature_selection.enabled
                    if select_features is None
                    else select_features
                ),
            ),
            calibration=replace(
                config.calibration,
                method=(
                    config.calibration.method
                    if calibration_method is None
                    else calibration_method
                ),
            ),
            promotion=replace(
                config.promotion,
                enabled=(
                    config.promotion.enabled if promote_model is None else promote_model
                ),
            ),
        )

        split_name = config.split_name
        n_jobs = config.n_jobs
        calibration_method = config.calibration.method
        tune_model = config.tuning.enabled
        register_model = config.register_model
        promote_model = config.promotion.enabled
        classifier_alias = config.model.classifier
        use_case = get_use_case(config.use_case)
        experiment_name = f"{use_case.name}-{split_name}"
        model_name = f"{use_case.name}-model"
        run_name = f"{use_case.name}-{classifier_alias}-{split_name}"
        manifest_file = settings.data_dir / f"manifests/{run_name}.json"

        split_metadata_path = resolved_split_dir / f"{split_name}.json"
        metadata = load_split_metadata(split_metadata_path)
        if metadata.strategy != use_case.split_strategy:
            raise ValueError(
                f"Split metadata '{split_metadata_path}' uses {metadata.strategy!r}, "
                f"but use case '{config.use_case}' requires "
                f"{use_case.split_strategy!r}."
            )

        logger.info("Loaded training configuration from '%s'.", config_file_path)
        logger.info(
            "Configured classifier alias '%s' with class selection strategy '%s'.",
            classifier_alias,
            use_case.class_selection_strategy,
        )
        logger.info(
            "Model registration is %s; model promotion is %s.",
            "enabled" if register_model else "disabled",
            "enabled" if register_model and promote_model else "disabled",
        )

        fit_df, validation_df, test_df = load_and_validate_training_splits(
            use_case=use_case,
            split_name=split_name,
            split_dir=resolved_split_dir,
            metadata=metadata,
        )
        if validation_df.empty:
            raise ValueError(
                "Training requires a nonempty validation cohort for SHAP; "
                "set split.validation_fraction > 0 and regenerate the splits."
            )
        if config.feature_selection.enabled and set(
            validation_df[use_case.target_column]
        ) != set(use_case.target_classes):
            raise ValueError(
                "Feature selection requires every target class in the validation cohort."
            )
        logger.info(
            "Loaded validated split '%s': %d fit, %d validation and %d test rows.",
            split_name,
            len(fit_df),
            len(validation_df),
            len(test_df),
        )
        split_metadata = {
            f"split_{key}": value
            for key, value in metadata.model_dump(exclude_none=True).items()
        }

        experiment_id = setup_local_experiment(
            experiment_name=experiment_name,
            tracking_uri=resolved_tracking_uri,
            artifact_dir=resolved_artifact_dir,
        )
        experiment = mlflow.get_experiment(experiment_id)
        logger.info(
            "MLflow experiment '%s' initialized with id '%s'.",
            experiment_name,
            experiment_id,
        )
        logger.info("Tracking URI: %s", mlflow.get_tracking_uri())
        logger.info("MLflow artifact location: %s", experiment.artifact_location)

        # Start an MLflow run for the training job and log the results
        logger.info(
            "Starting MLflow run '%s' in experiment '%s'.",
            run_name,
            experiment_name,
        )
        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=run_name,
        ):
            active_run = mlflow.active_run()
            if active_run is None:
                raise RuntimeError("MLflow did not create an active training run.")
            run_id = active_run.info.run_id
            logger.info("Started MLflow run '%s'.", run_id)
            mlflow.set_tags(
                {
                    "config_file": str(config_file),
                    "run_name": run_name,
                    "classifier": classifier_alias,
                    "split_name": split_name,
                }
            )
            try:
                git_revision = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    check=True,
                    capture_output=True,
                    text=True,
                    cwd=Path(__file__).resolve().parents[2],
                ).stdout.strip()
            except (OSError, subprocess.CalledProcessError) as exc:
                logger.warning("Unable to resolve Git revision for the run: %s", exc)
            else:
                mlflow.set_tag("git_commit", git_revision)
            for env_name, tag_name in (
                ("DVC_EXP_NAME", "dvc_experiment_name"),
                ("DVC_EXP_REV", "dvc_experiment_revision"),
            ):
                if env_value := os.environ.get(env_name):
                    mlflow.set_tag(tag_name, env_value)
            mlflow.log_params(split_metadata)
            logger.info("Logged split metadata to MLflow: %s.", split_metadata)
            model_params_override = None
            if tune_model:
                tuning_result = optimize_hyperparameters(
                    use_case=use_case,
                    config=config,
                    train_df=fit_df,
                    n_jobs=n_jobs,
                )
                tuning_params = {
                    "tuning_n_trials": tuning_result.n_trials,
                    "tuning_n_splits": tuning_result.n_splits,
                    "tuning_n_jobs": n_jobs,
                    "tuning_metric": tuning_result.metric,
                    "tuning_best_params": json.dumps(
                        tuning_result.best_params,
                        sort_keys=True,
                    ),
                }
                mlflow.log_params(tuning_params)
                mlflow.log_metric(
                    f"tuning_cv_{tuning_result.metric}",
                    tuning_result.best_score,
                )
                logger.info(
                    "Logged tuning results to MLflow: %s=%.6f; best parameters=%s.",
                    tuning_result.metric,
                    tuning_result.best_score,
                    tuning_result.best_params,
                )
                model_params_override = tuning_result.best_params
            else:
                logger.info(
                    "Hyperparameter tuning is disabled for this run; using configured "
                    "classifier parameters."
                )
            result = train_model(
                use_case=use_case,
                config=config,
                fit_df=fit_df,
                validation_df=validation_df,
                test_df=test_df,
                model_params_override=model_params_override,
                calibration_method=calibration_method,
                n_jobs=n_jobs,
            )
            log_shap_plots(
                model=result.trained_pipeline,
                fit_df=fit_df,
                validation_df=validation_df,
                use_case=use_case,
                config=config,
            )
            result.metrics["promotion_score"] = round(
                PromotionService.calculate_weighted_score(
                    result.metrics,
                    config.promotion.metric_weights,
                ),
                5,
            )
            model_info = log_experiment_result(
                use_case=use_case,
                result=result,
                config=config,
                config_file_path=config_file_path,
                calibration_method=calibration_method,
                tune_model=tune_model,
                register_model=register_model,
                promote_model=promote_model,
            )
            logger.info(
                "Training results logged to MLflow run '%s' (model URI: '%s').",
                run_id,
                model_info.model_uri,
            )
        registered_model_version = None
        promotion_decision_dict = {}
        if register_model:
            registry = ModelRegistry()
            registered_version = registry.register_model(
                model_info=model_info,
                model_name=model_name,
            )
            registered_model_version = int(registered_version.version)
            if promote_model:
                champion = registry.get_champion_version(model_name=model_name)

                if champion:
                    logger.info("Retrieving metric for current champion model.")
                    if len(use_case.target_classes) > 2:
                        registry.validate_multiclass_comparison(
                            run_id=champion.run_id,
                            expected_use_case=use_case.name,
                            target_classes=use_case.target_classes,
                        )
                    champion_metrics = registry.get_metrics_by_alias(
                        model_name=model_name,
                        model_alias="champion",
                    )
                else:
                    logger.info(
                        "No champion model exists in registry for '%s'.",
                        model_name,
                    )
                    champion_metrics = None

                # Promotion requires a strict weighted-score improvement.
                promotion_service = PromotionService()
                promotion_decision = promotion_service.evaluate_weighted_candidate(
                    candidate_metrics=result.metrics,
                    champion_metrics=champion_metrics,
                    metric_weights=config.promotion.metric_weights,
                    min_delta=config.promotion.min_delta,
                )
                promotion_decision_dict = promotion_decision.model_dump()

                if promotion_decision.promote:
                    logger.info(
                        "Promoting candidate model to champion: %s",
                        promotion_decision.reason,
                    )
                    if promotion_decision.score_delta is not None:
                        logger.info(
                            "The weighted quality score delta was '%.4f'.",
                            promotion_decision.score_delta,
                        )
                    promotion_service.promote_candidate(
                        decision=promotion_decision,
                        registry=registry,
                        model_name=model_name,
                        candidate_version=registered_model_version,
                    )
                    logger.info(
                        "Candidate model '%s' version %s was promoted to champion.",
                        model_name,
                        registered_model_version,
                    )
                else:
                    logger.warning(
                        "No promotion of candidate model: %s",
                        promotion_decision.reason,
                    )
            else:
                logger.info(
                    "Model promotion is disabled; registered model has no alias."
                )
        else:
            logger.info(
                "Model registration is disabled; skipping registry and promotion steps."
            )

        if register_model or write_manifest:
            run = mlflow.get_run(run_id)
            run_start = datetime.fromtimestamp(
                run.info.start_time / 1000, tz=UTC
            ).isoformat(timespec="seconds")
            run_end = datetime.fromtimestamp(
                run.info.end_time / 1000, tz=UTC
            ).isoformat(timespec="seconds")

            manifest = TrainingManifest(
                run=ManifestRun(
                    run_id=run_id,
                    run_name=run_name,
                    run_start=run_start,
                    run_end=run_end,
                ),
                model=ManifestModel(
                    use_case=use_case.name,
                    model_name=model_name,
                    model_version=registered_model_version,
                    model_reference=LoggedModelReference.from_model_info(model_info),
                    description=use_case.description,
                ),
                data=ManifestData(
                    target_column=use_case.target_column,
                    time_column=use_case.time_column,
                    split_name=split_name,
                    split_metadata=split_metadata,
                ),
                training=ManifestTraining(
                    classifier_name=result.classifier_config["model_name"],
                    classifier_alias=classifier_alias,
                    target_classes=use_case.target_classes,
                    feature_count=len(result.feature_names_out),
                    feature_names_in=result.feature_names_in,
                    feature_names_out=result.feature_names_out,
                    calibration=calibration_method,
                    n_jobs=n_jobs,
                    tuning_enabled=tune_model,
                    class_selection_strategy=use_case.class_selection_strategy,
                    threshold_data=result.threshold_data,
                    threshold=result.threshold,
                ),
                evaluation=ManifestEvaluation(metrics=result.metrics),
                lifecycle=ManifestLifecycle(
                    registration_enabled=register_model,
                    promotion_enabled=(register_model and promote_model),
                    promotion_decision=promotion_decision_dict,
                ),
            )

            model_card = ModelCardBuilder().build(
                config=config,
                context=manifest,
            )

            if register_model:
                registry.update_model_description(
                    model_name=model_name,
                    model_version=registered_model_version,
                    description=model_card,
                )

            with mlflow.start_run(run_id=run_id):
                logger.info("Logging model card to MLflow.")
                log_model_card(model_card)
                if write_manifest:
                    manifest.write(manifest_file)
                    mlflow.log_artifact(
                        local_path=str(manifest_file),
                        artifact_path="manifest",
                    )
                    logger.info(
                        "Wrote training manifest to '%s' and logged it to MLflow.",
                        manifest_file,
                    )

        logger.info(
            "Training job completed for classifier '%s' on split '%s' "
            "(MLflow run '%s').",
            classifier_alias,
            split_name,
            run_id,
        )
        return result
    except Exception:
        logger.exception(
            "Training job failed while processing config '%s'.",
            config_file,
        )
        raise
