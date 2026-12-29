"""MLflow persistence for the separate forecasting prediction contract."""

import hashlib
import json
import logging
from copy import copy, deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from matplotlib.figure import Figure
from mlflow.exceptions import MlflowException
from mlflow.models import ModelSignature, infer_signature
from sklearn.base import BaseEstimator
from utilsforecast.plotting import plot_series

from mlkit.data.forecast_fourier import add_fourier_features
from mlkit.evaluation import BeeswarmPlot, shap_beeswarm_regressor
from mlkit.tracking.forecast_model_card import (
    ForecastModelCardContext,
    build_forecast_model_card,
    forecast_training_facts,
)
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


def _plot_forecast_series(
    use_case: ForecastingUseCase,
    result: ForecastingTrainingResult,
    history_df: pd.DataFrame,
    series: str,
) -> Figure:
    """
    Plot forecast series for a single series.

    Args:
        use_case: Forecasting use case.
        result: Training result with predictions.
        history_df: Historical data.
        series: Series identifier.

    Returns:
        Figure with forecast plots.

    Raises:
        ValueError: If no validation windows exist.
    """
    series_col = use_case.series_column
    time_col = use_case.time_column
    target_col = use_case.target_column
    series_history = history_df.loc[
        history_df[series_col] == series, [series_col, time_col, target_col]
    ].sort_values(time_col)
    series_predictions = result.predictions.loc[
        result.predictions[series_col] == series
    ]
    histories = []
    forecasts = []
    origins = []
    for index, (origin, window) in enumerate(
        series_predictions.groupby("origin", sort=True)
    ):
        origin = pd.Timestamp(origin)
        plot_id = str(index)
        history = (
            series_history.loc[series_history[time_col] <= origin]
            .tail(2 * result.season_length)
            .copy()
        )
        history[series_col] = plot_id
        forecast = (
            window[[series_col, time_col, target_col, "prediction", "baseline"]]
            .sort_values(time_col)
            .copy()
        )
        forecast[series_col] = plot_id
        histories.append(history)
        forecasts.append(forecast)
        origins.append(origin)

    if not origins:
        raise ValueError(f"No validation windows for series {series!r}.")

    n_cols = 1 if len(origins) == 1 else 2
    n_rows = (len(origins) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(16, 3.5 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )
    try:
        plot_series(
            df=pd.concat(histories, ignore_index=True),
            forecasts_df=pd.concat(forecasts, ignore_index=True),
            ids=[str(index) for index in range(len(origins))],
            plot_random=False,
            models=["prediction", "baseline"],
            id_col=series_col,
            time_col=time_col,
            target_col=target_col,
            ax=axes,
        )
        fig.suptitle(f"{series_col}: {series}")
        for axis, origin in zip(axes.flat, origins):
            axis.set_title(f"Origin: {origin.isoformat()}")
            axis.axvline(origin, color="black", linestyle="--", linewidth=1)
            if use_case.horizon == 1:
                for line in axis.lines[:3]:
                    line.set_marker(".")
        return fig
    finally:
        plt.close(fig)


def _log_forecast_figures(
    use_case: ForecastingUseCase,
    result: ForecastingTrainingResult,
    history_df: pd.DataFrame,
) -> None:
    """Log forecast figures for each series to MLflow.

    Args:
        use_case: Forecasting use case.
        result: Training result with predictions.
        history_df: Historical data.

    Raises:
        ValueError: If plotting fails.
    """
    for index, series in enumerate(result.series_ids, start=1):
        try:
            figure = _plot_forecast_series(use_case, result, history_df, series)
            mlflow.log_figure(
                figure,
                artifact_file=f"forecast/validation/series_{index:04d}.png",
                save_kwargs={"bbox_inches": "tight"},
            )
        except (MlflowException, OSError, RuntimeError, ValueError):
            logger.warning(
                "Could not log validation figure for series %s.", series, exc_info=True
            )


def _forecast_shap_inputs(
    result: ForecastingTrainingResult,
    history_df: pd.DataFrame,
    use_case: ForecastingUseCase,
) -> tuple[BaseEstimator, pd.DataFrame]:
    """Build generated one-step features without mutating the fitted forecast.

    Args:
        result: Training result.
        history_df: Historical data.
        use_case: Forecasting use case.

    Returns:
        Estimator and DataFrame of generated features.

    Raises:
        ValueError: If features are invalid, missing, or mismatched.
        TypeError: If estimator is missing.
    """
    fit_history = history_df.loc[
        history_df[use_case.time_column] <= result.cutoff
    ].copy()
    if result.features.fourier:
        fit_history = add_fourier_features(
            df=fit_history, use_case=use_case, features=result.features
        )
    preprocessing_model = copy(result.model)
    preprocessing_model.ts = copy(result.model.ts)
    preprocessing_model.ts.lag_transforms = deepcopy(result.model.ts.lag_transforms)
    preprocessing_model.ts.target_transforms = deepcopy(
        result.model.ts.target_transforms
    )
    generated = preprocessing_model.preprocess(
        df=fit_history,
        id_col=use_case.series_column,
        time_col=use_case.time_column,
        target_col=use_case.target_column,
        static_features=[],
    )
    feature_names = [
        *use_case.dynamic_feature_columns,
        *result.features.fourier_feature_columns,
        *result.model.ts.features,
    ]
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError("Forecast model must have unique generated features.")
    if not set(feature_names).issubset(generated.columns):
        raise ValueError("Generated forecast features do not match the fitted model.")
    estimator = result.model.models_.get("forecast")
    if not isinstance(estimator, BaseEstimator):
        raise TypeError("Forecast model has no fitted 'forecast' estimator.")
    n_features = getattr(estimator, "n_features_in_", len(feature_names))
    if n_features != len(feature_names):
        raise ValueError("Generated features do not match the fitted estimator.")
    estimator_features = getattr(estimator, "feature_names_in_", None)
    if estimator_features is not None and list(estimator_features) != feature_names:
        raise ValueError("Generated feature names do not match the fitted estimator.")
    return estimator, generated.loc[:, feature_names]


def _log_forecast_shap(
    result: ForecastingTrainingResult,
    history_df: pd.DataFrame,
    use_case: ForecastingUseCase,
) -> None:
    """Log a bounded beeswarm for the final fitted one-step estimator.

    Args:
        result: Training result.
        history_df: Historical data.
        use_case: Forecasting use case.
    """
    failures: list[str] = []
    plots: list[BeeswarmPlot] = []
    try:
        estimator, feature_rows = _forecast_shap_inputs(
            result=result,
            history_df=history_df,
            use_case=use_case,
        )
        plot = shap_beeswarm_regressor(
            model=estimator,
            background=feature_rows,
            X=feature_rows,
            max_background=25,
            max_samples=25,
            max_display=10,
            random_state=result.training_seed,
        )
        plots.append(plot)
        mlflow.log_figure(
            figure=plot.figure,
            artifact_file="forecast/shap/one_step_estimator.png",
            save_kwargs={"bbox_inches": "tight"},
        )
        mlflow.log_dict(
            {
                "explanation_target": "final_fitted_one_step_estimator",
                "output_scale": (
                    "mlforecast_target_transform_scale"
                    if result.feature_config.get("target_transforms")
                    else "target_units"
                ),
                "features": list(feature_rows.columns),
                "available_rows": len(feature_rows),
                "max_background": 25,
                "max_samples": 25,
                "max_display": 10,
            },
            artifact_file="forecast/shap/metadata.json",
        )
    except Exception:
        logger.exception("Could not generate or log forecasting SHAP beeswarm.")
        failures.append("one-step estimator")
    finally:
        for plot in plots:
            plt.close(plot.figure)

    try:
        mlflow.set_tag("forecast_shap_status", "failed" if failures else "complete")
        if failures:
            mlflow.log_dict(
                {"failed": failures},
                artifact_file="forecast/shap/failures.json",
            )
    except Exception:
        logger.exception("Unable to record forecasting SHAP diagnostic status.")


class ForecastPythonModel(mlflow.pyfunc.PythonModel):
    """Expose validated forecast prediction as an MLflow pyfunc model."""

    def __init__(
        self, use_case: ForecastingUseCase, result: ForecastingTrainingResult
    ) -> None:
        self.use_case = use_case
        self.model = result.model
        self.features = result.features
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
        future_df = None
        if self.use_case.dynamic_features:
            target = self.use_case.target_column
            if target not in model_input.columns:
                raise ValueError("Forecast model input must include the target column.")
            future_df = model_input.loc[model_input[target].isna()].drop(
                columns=[target]
            )
            model_input = model_input.loc[model_input[target].notna()]
        return predict_forecast(
            model=self.model,
            use_case=self.use_case,
            features=self.features,
            history_df=model_input,
            min_history=self.min_history,
            series_ids=self.series_ids,
            fitted_cutoff=self.fitted_cutoff,
            future_df=future_df,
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
    future_example: pd.DataFrame | None = None,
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
        future_example: Future dynamic features for the logged input example.
    """
    training = ManifestForecast.from_use_case(
        use_case=use_case,
        min_history=result.min_history,
        series_ids=result.series_ids,
        cutoff=result.cutoff.isoformat(),
        features=result.features,
    )
    fitted_contract = ManifestForecast.from_use_case(
        use_case=result.use_case,
        min_history=result.min_history,
        series_ids=result.series_ids,
        cutoff=result.cutoff.isoformat(),
        features=result.features,
    )
    if result.use_case.name != use_case.name or fitted_contract != training:
        raise ValueError("Forecast result does not match the use case contract.")
    model = ForecastPythonModel(use_case, result)
    example_df = history_df.loc[
        history_df[use_case.time_column] <= result.cutoff
    ].copy()
    if use_case.dynamic_features:
        if future_example is None:
            raise ValueError(
                "Future covariates are required for the model input example."
            )
        future_example = use_case.validate_future(
            future_example, series_ids=result.series_ids, cutoff=result.cutoff
        )
        example_df = pd.concat([example_df, future_example], ignore_index=True)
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
        mlflow.log_params(
            {
                "training_random_state": result.training_seed,
                "model_random_state": result.model_seed,
            }
        )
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
        if result.tuning is not None:
            mlflow.log_dict(
                dictionary=asdict(result.tuning), artifact_file="forecast/tuning.json"
            )
        if result.early_stopping is not None:
            mlflow.log_dict(
                dictionary=result.early_stopping,
                artifact_file="forecast/early_stopping.json",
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
        _log_forecast_figures(use_case, result, history_df)
        _log_forecast_shap(result, history_df, use_case)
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
        registry = ModelRegistry() if register_model else None
        version = (
            registry.register_model(
                model_info=model_info,
                model_name=model_name,
            )
            if registry is not None
            else None
        )
        try:
            model_version = int(version.version) if version is not None else None
            facts = forecast_training_facts(
                ForecastModelCardContext(
                    result=result,
                    run_id=tracker.run_id,
                    run_name=tracker.run_name,
                    run_start=tracker.run_start,
                    model_uri=model_info.model_uri,
                    model_name=model_name,
                    model_version=model_version,
                    dataset_name=provenance.get("dataset_name")
                    if provenance is not None
                    else None,
                )
            )
            card = build_forecast_model_card(facts)
            mlflow.log_dict(facts, artifact_file="documentation/training_facts.json")
            mlflow.log_text(card, artifact_file="documentation/model_card.md")
            if registry is not None and model_version is not None:
                registry.update_model_description(
                    model_name=model_name,
                    model_version=model_version,
                    description=card,
                )

            manifest = ForecastingManifest(
                run=ManifestRun(run_id=tracker.run_id),
                model=ManifestModel(
                    use_case=use_case.name,
                    model_name=model_name,
                    model_version=model_version,
                    model_reference=LoggedModelReference.from_model_info(model_info),
                ),
                training=training,
            )
            tracker.stage_manifest(
                text=manifest.serialize(),
                path=manifest_path,
            )
        except Exception:
            if version is not None:
                logger.exception(
                    "Forecast run failed after registering model '%s' version %s; "
                    "the registered version is not rolled back.",
                    model_name,
                    version.version,
                )
            raise
