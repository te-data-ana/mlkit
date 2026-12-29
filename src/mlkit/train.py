import hashlib
import json
import logging
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml

from mlkit.config import load_config
from mlkit.config.schemas import ForecastConfig
from mlkit.config.settings import RuntimeSettings
from mlkit.data.forecasting import read_forecast_history
from mlkit.data.splitting import load_and_validate_training_splits, load_split_metadata
from mlkit.tracking import (
    ModelRegistry,
    PromotionService,
    log_experiment_result,
    log_shap_plots,
    training_run,
)
from mlkit.tracking.forecasting import log_forecast
from mlkit.tracking.manifest import (
    LoggedModelReference,
    ManifestModel,
    ManifestRun,
    ManifestTraining,
    TrainingManifest,
)
from mlkit.training import (
    TrainingResult,
    optimize_hyperparameters,
    train_model,
)
from mlkit.training.forecasting import ForecastingTrainingResult, train_forecast
from mlkit.use_cases import get_forecasting_use_case, get_use_case

logger = logging.getLogger(__name__)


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
    model_random_state: int | Literal["inherit"] | None = None,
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
        write_manifest: Write the exact-model manifest locally and to MLflow.
        settings: Runtime snapshot used for unspecified directories and
            tracking locations.
        random_state: Optional root seed overriding the training config.
        training_random_state: Tuning/CV seed override or ``inherit``.
        model_random_state: Model seed override or ``inherit``.

    Returns:
        TrainingResult containing the fitted pipeline, metrics, model
        configuration, feature names, and selected threshold.

    Raises:
        FileNotFoundError: If the configuration, split metadata, or training
            data file is not found.
        pydantic.ValidationError: If a training record violates its schema.
        TypeError: If run-time boolean options are not booleans.
        ValueError: If a run-time training option, model, or promotion
            operation is invalid.

    Side Effects:
        Logs an MLflow run and, when enabled, registers an immutable model
        version. The ``champion`` alias changes only after successful promotion.
    """

    warnings.filterwarnings(
        "ignore",
        message=r"'force_all_finite' was renamed to 'ensure_all_finite'",
        category=FutureWarning,
        module=r"sklearn\.utils\.deprecation",
    )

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
                model=(
                    config.seed_overrides.model
                    if model_random_state is None
                    else None
                    if model_random_state == "inherit"
                    else model_random_state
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
        model_alias = config.model.model_alias
        use_case = get_use_case(config.use_case)
        if promote_model:
            PromotionService.validate_configuration(
                task=use_case.task,
                metric_weights=config.promotion.metric_weights,
                min_delta=config.promotion.min_delta,
            )
        experiment_name = f"{use_case.name}-{split_name}"
        model_name = f"{use_case.name}-model"
        run_name = f"{use_case.name}-{model_alias}-{split_name}"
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
            "Configured model alias '%s' with class selection strategy '%s'.",
            model_alias,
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
        if (
            use_case.task == "classification"
            and config.feature_selection.enabled
            and set(validation_df[use_case.target_column]) != set(use_case.class_labels)
        ):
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

        registered_model_version = None
        promotion_attempted = False
        promoted = False
        try:
            with training_run(
                experiment_name=experiment_name,
                run_name=run_name,
                tracking_uri=resolved_tracking_uri,
                artifact_dir=resolved_artifact_dir,
            ) as tracker:
                run_id = tracker.run_id
                tracker.log_context(
                    config_file=config_file,
                    model_alias=model_alias,
                    split_name=split_name,
                    split_metadata=split_metadata,
                )
                model_params_override = None
                if tune_model:
                    tuning_result = optimize_hyperparameters(
                        use_case=use_case,
                        config=config,
                        train_df=fit_df,
                        n_jobs=n_jobs,
                    )
                    tracker.log_tuning(result=tuning_result, n_jobs=n_jobs)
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
                        "model parameters."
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
                if use_case.task == "classification":
                    result.metrics["promotion_score"] = (
                        PromotionService.calculate_weighted_score(
                            metrics=result.metrics,
                            metric_weights=config.promotion.metric_weights,
                        )
                    )
                model_info = log_experiment_result(
                    use_case=use_case,
                    result=result,
                    config=config,
                    config_file_path=config_file_path,
                )
                logger.info(
                    "Training results logged to MLflow run '%s' (model URI: '%s').",
                    run_id,
                    model_info.model_uri,
                )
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
                            champion_metrics = registry.get_comparable_metrics(
                                run_id=champion.run_id,
                                expected_use_case=use_case,
                                split_name=split_name,
                                split_metadata=split_metadata,
                            )
                        else:
                            logger.info(
                                "No champion model exists in registry for '%s'.",
                                model_name,
                            )
                            champion_metrics = None

                        promotion_service = PromotionService()
                        promotion_decision = promotion_service.evaluate_candidate(
                            task=use_case.task,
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
                            promotion_attempted = True
                            promotion_service.promote_candidate(
                                decision=promotion_decision,
                                registry=registry,
                                model_name=model_name,
                                candidate_version=registered_model_version,
                            )
                            promoted = True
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

                model_card = tracker.log_documentation(
                    use_case=use_case,
                    config=config,
                    result=result,
                    split_metadata=split_metadata,
                    model_info=model_info,
                    model_name=model_name,
                    model_version=registered_model_version,
                    promotion_decision=promotion_decision_dict,
                    # manifest_path=manifest_file if write_manifest else None,
                )
                if write_manifest:
                    manifest = TrainingManifest(
                        run=ManifestRun(run_id=run_id),
                        model=ManifestModel(
                            use_case=use_case.name,
                            model_name=model_name,
                            model_version=registered_model_version,
                            model_reference=LoggedModelReference.from_model_info(
                                model_info
                            ),
                        ),
                        training=ManifestTraining.from_use_case(
                            use_case=use_case,
                            threshold=result.threshold,
                        ),
                    )
                    text = manifest.serialize()
                    tracker.stage_manifest(text=text, path=manifest_file)
                if register_model:
                    registry.update_model_description(
                        model_name=model_name,
                        model_version=registered_model_version,
                        description=model_card,
                    )

        except Exception:
            if registered_model_version is not None:
                logger.error(
                    "Training failed after registering model '%s' version %s. "
                    "Promotion attempted=%s, completed=%s; registry aliases may "
                    "have changed and are not rolled back.",
                    model_name,
                    registered_model_version,
                    promotion_attempted,
                    promoted,
                )
            raise

        logger.info(
            "Training job completed for model '%s' on split '%s' (MLflow run '%s').",
            model_alias,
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
