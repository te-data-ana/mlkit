"""Leakage-free rolling training and evaluation of forecast models."""

import logging
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import effective_n_jobs
from mlforecast import MLForecast
from pandas.tseries.frequencies import to_offset
from threadpoolctl import threadpool_limits

from mlkit.common.timing import Timer
from mlkit.config.forecasting import ForecastFeatures
from mlkit.config.seeds import resolve_seed
from mlkit.config.tuning import TuningConfig
from mlkit.forecasting.config import ForecastEarlyStoppingConfig
from mlkit.forecasting.features import add_fourier_features
from mlkit.forecasting.metrics import evaluate_forecast
from mlkit.forecasting.model import create_forecast_model
from mlkit.forecasting.tuning import (
    ForecastTuningResult,
    select_forecast_iterations,
    tune_forecast,
)
from mlkit.forecasting.windows import validation_window_starts
from mlkit.models.catalog import MODEL_CATALOG
from mlkit.use_cases.forecasting import ForecastingUseCase

logger = logging.getLogger("mlkit.training.forecasting")


@dataclass
class ForecastingTrainingResult:
    """A fitted forecast and its rolling evaluation."""

    model: MLForecast
    model_config: dict[str, Any]
    use_case: ForecastingUseCase
    metrics: dict[str, float | None]
    window_metrics: list[dict[str, Any]]
    predictions: pd.DataFrame
    cutoff: pd.Timestamp
    min_history: int
    season_length: int
    series_ids: tuple[str, ...]
    features: ForecastFeatures
    feature_config: dict[str, Any]
    training_seed: int
    model_seed: int
    fitted_rows: int
    fitted_start: pd.Timestamp
    num_validation_windows: int
    validation_step_size: int
    refit_every: int | None
    tuning: ForecastTuningResult | None = None
    early_stopping: dict[str, Any] | None = None


def predict_forecast(
    model: MLForecast,
    use_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    *,
    features: ForecastFeatures,
    min_history: int,
    series_ids: tuple[str, ...],
    fitted_cutoff: pd.Timestamp,
    future_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Predict the configured horizon from explicit, validated observed history.

    Args:
        model: Fitted forecast model.
        use_case: Forecasting use case.
        history_df: Observed history DataFrame used for prediction.
        features: Model feature configuration used to fit the model.
        min_history: Required observations per series.
        series_ids: IDs of series to predict.
        fitted_cutoff: Last timestamp used to fit the model.
        future_df: Future dynamic features for every series and forecast step.

    Returns:
        Forecast series combined in a DataFrame, indexed by series and time,
        containing predictions for the horizon defined by the use case.

    Raises:
        ValueError: If forecast history does not contain the right series or cutoff.
        ValueError: If forecast returns unexpected or invalid columns.
    """
    history_df = use_case.validate(history_df, min_history=min_history)
    if set(history_df[use_case.series_column]) != set(series_ids):
        raise ValueError("Forecast history must contain exactly the fitted series.")
    ends = history_df.groupby(use_case.series_column)[use_case.time_column].max()
    if ends.nunique() != 1:
        raise ValueError("Forecast history series must share a cutoff.")
    history_end = ends.iloc[0]
    frequency = pd.Timedelta(to_offset(use_case.frequency).nanos, unit="ns")
    if history_end < fitted_cutoff or (history_end - fitted_cutoff) % frequency:
        raise ValueError(
            "Forecast history must end on or after the fitted cutoff grid."
        )
    if use_case.dynamic_features:
        if future_df is None:
            raise ValueError("Future covariates are required for this forecast.")
        future_df = use_case.validate_future(
            future_df, series_ids=series_ids, cutoff=history_end
        )
    elif future_df is not None:
        raise ValueError("This forecast does not accept future covariates.")

    if features.fourier:
        history_df = add_fourier_features(
            df=history_df, use_case=use_case, features=features
        )
        if future_df is None:
            future_df = pd.MultiIndex.from_product(
                [
                    series_ids,
                    pd.date_range(
                        start=history_end + frequency,
                        periods=use_case.horizon,
                        freq=use_case.frequency,
                    ),
                ],
                names=[use_case.series_column, use_case.time_column],
            ).to_frame(index=False)
        future_df = add_fourier_features(
            df=future_df, use_case=use_case, features=features
        )

    # MLForecast refits transforms on new_df; keep the fitted model unchanged.
    prediction_model = copy(model)
    prediction_model.ts = copy(model.ts)
    prediction_model.ts.lag_transforms = deepcopy(model.ts.lag_transforms)
    prediction_model.ts.target_transforms = deepcopy(model.ts.target_transforms)
    forecasts = prediction_model.predict(
        h=use_case.horizon,
        new_df=history_df,
        X_df=future_df,
    )
    forecasts = forecasts.rename(columns={"forecast": "prediction"})
    if "prediction" in forecasts and not np.isfinite(forecasts["prediction"]).all():
        raise ValueError("Forecast model returned non-finite predictions.")
    if use_case.target_type in ("nonnegative_continuous", "count"):
        forecasts["prediction"] = forecasts["prediction"].clip(lower=0)
    columns = [use_case.series_column, use_case.time_column, "prediction"]
    if set(forecasts.columns) != set(columns):
        raise ValueError("Forecast model returned unexpected columns.")
    expected = pd.MultiIndex.from_product(
        [
            series_ids,
            pd.date_range(
                start=history_end + frequency,
                periods=use_case.horizon,
                freq=use_case.frequency,
            ),
        ],
        names=[use_case.series_column, use_case.time_column],
    )
    actual = pd.MultiIndex.from_frame(forecasts[columns[:2]])
    if (
        actual.has_duplicates
        or len(actual) != len(expected)
        or not actual.difference(expected).empty
        or not np.isfinite(forecasts["prediction"]).all()
    ):
        raise ValueError("Forecast model returned invalid series or timestamps.")

    return forecasts.loc[:, columns].sort_values(columns[:2]).reset_index(drop=True)


def train_forecast(
    use_case: ForecastingUseCase,
    df: pd.DataFrame,
    *,
    model_alias: str,
    min_history: int,
    season_length: int,
    features: ForecastFeatures,
    model_params: Mapping[str, Any] | None = None,
    early_stopping: ForecastEarlyStoppingConfig | None = None,
    random_state: int = 42,
    training_random_state: int | None = None,
    model_random_state: int | None = None,
    n_jobs: int = 1,
    num_validation_windows: int = 3,
    step_size: int | None = None,
    refit_every: int | None = 1,
    tuning: TuningConfig | None = None,
) -> ForecastingTrainingResult:
    """Evaluate rolling origins and fit a final model on all observations.

    Args:
        use_case: Forecasting use case.
        df: DataFrame used to fit and evaluate the forecast model.
        model_alias: Model to use.
        min_history: Required observations per series at prediction time.
        season_length: Seasonal period for the baseline and MASE.
        features: Feature and target transform configuration.
        model_params: Model parameters.
        early_stopping: LightGBM forecast stopping settings.
        random_state: Root seed inherited by unspecified component seeds.
        training_random_state: Optional tuning and SHAP seed.
        model_random_state: Optional estimator seed.
        n_jobs: Total CPU job budget for tuning, estimators and feature computation.
        num_validation_windows: Number of validation windows.
        step_size: Distance between origins used in validation; defaults to the horizon.
        refit_every: Refit interval in number of windows, or None to fit only once.
        tuning: Optional forecast hyperparameter optimization settings.

    Returns:
        Training result with forecasts and metrics.

    Raises:
        ValueError: If training DataFrame is invalid, e.g. too short, missing series, or inconsistent grid.
        ValueError: If model creation or fitting fails.
        ValueError: If ``n_jobs`` is not a positive integer or -1.
        ValueError: If forecast fails or returns invalid series or timestamps.
    """
    training_seed = resolve_seed(random_state, training_random_state)
    model_seed = resolve_seed(random_state, model_random_state)
    if model_params is not None and "random_state" in model_params:
        raise ValueError(
            "Set model randomness using seeds.model, not model_params.random_state."
        )
    if type(n_jobs) is not int or n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs must be a positive integer or -1.")
    effective_jobs = effective_n_jobs(n_jobs)
    if type(num_validation_windows) is not int or num_validation_windows < 1:
        raise ValueError("Validation windows must be a positive integer.")
    if type(min_history) is not int or min_history < 1:
        raise ValueError("Minimum forecast history must be a positive integer.")
    if type(season_length) is not int or season_length < 1:
        raise ValueError("Season length must be a positive integer.")
    if step_size is not None and (type(step_size) is not int or step_size < 1):
        raise ValueError("Validation step size must be a positive integer.")
    if refit_every is not None and (type(refit_every) is not int or refit_every < 1):
        raise ValueError("Refit interval must be a positive integer or None.")
    features.validate_history(min_history)
    _, feature_config = features.compile()
    feature_config["freq"] = use_case.frequency

    required_history = max(min_history + 1, season_length)
    df = use_case.validate(df, min_history=required_history)
    if features.fourier:
        df = add_fourier_features(df=df, use_case=use_case, features=features)
    series_col, time_col, target_col = (
        use_case.series_column,
        use_case.time_column,
        use_case.target_column,
    )
    series_ids = tuple(sorted(df[series_col].unique()))
    grids = [tuple(group[time_col]) for _, group in df.groupby(series_col)]
    if any(grid != grids[0] for grid in grids[1:]):
        raise ValueError("Forecast training requires a common series timestamp grid.")
    times = pd.DatetimeIndex(grids[0])
    h = use_case.horizon
    step = h if step_size is None else step_size
    starts = validation_window_starts(len(times), h, num_validation_windows, step)
    evaluation_start = starts[0]
    if evaluation_start < required_history:
        raise ValueError(
            "Insufficient history for lag features and evaluation windows."
        )
    logger.info(
        "Validated forecast history: %d rows, %d series, from %s to %s; "
        "frequency=%s, horizon=%d, validation windows=%d, step=%d, refit=%s.",
        len(df),
        len(series_ids),
        times[0],
        times[-1],
        use_case.frequency,
        h,
        num_validation_windows,
        step,
        refit_every,
    )
    tuning_result = None
    early_stopping_info = None
    effective_params = dict(model_params or {})
    stopping = early_stopping or ForecastEarlyStoppingConfig()
    if tuning is not None and tuning.enabled:
        if tuning.metric != "mae":
            raise ValueError("Forecast tuning metric must be mae.")
        first_outer_start = evaluation_start
        if first_outer_start < required_history + h + (tuning.n_splits - 1) * step:
            raise ValueError("Insufficient history for forecast tuning windows.")
        tuning_df = df.loc[df[time_col] <= times[first_outer_start - 1]]
        tuning_result = tune_forecast(
            use_case=use_case,
            df=tuning_df,
            model_alias=model_alias,
            model_params=effective_params,
            features=features,
            tuning=tuning,
            early_stopping=early_stopping,
            random_state=training_seed,
            model_random_state=model_seed,
            n_jobs=n_jobs,
            step_size=step,
            refit_every=refit_every,
        )
        effective_params.update(tuning_result.best_params)
        early_stopping_info = tuning_result.early_stopping
    else:
        logger.info("Forecast hyperparameter tuning is disabled.")
        if model_alias == "lgbm" and stopping.enabled:
            minimum_history = required_history + h + (stopping.n_windows - 1) * step
            if evaluation_start < minimum_history:
                raise ValueError(
                    "Insufficient history before the first forecast validation "
                    f"window for {stopping.n_windows} early-stopping windows."
                )
            stopping_df = df.loc[df[time_col] <= times[evaluation_start - 1]]
            selection = select_forecast_iterations(
                use_case=use_case,
                df=stopping_df,
                features=features,
                model_params=effective_params,
                stopping=stopping,
                n_windows=stopping.n_windows,
                random_state=model_seed,
                step_size=step,
            )
            effective_params["n_estimators"] = selection.best_iteration
            early_stopping_info = {
                **stopping.model_dump(),
                "n_estimators_cap": selection.n_estimators_cap,
                "best_iteration": selection.best_iteration,
                "best_score": selection.best_score,
                "metric": "mae",
                "n_windows": stopping.n_windows,
            }
            logger.info(
                "Forecast early stopping selected %d of %d iterations.",
                selection.best_iteration,
                selection.n_estimators_cap,
            )

    model, config = create_forecast_model(
        use_case,
        model_alias,
        features=features,
        model_params=effective_params,
        random_state=model_seed,
        n_jobs=n_jobs,
        num_threads=effective_jobs,
    )
    supports_n_jobs = (
        MODEL_CATALOG.get(model_alias, {})
        .get("regression", {})
        .get("supports_n_jobs", False)
    )
    thread_limit = 1 if supports_n_jobs else effective_jobs
    logger.info("Starting rolling forecast cross-validation.")
    with threadpool_limits(limits=thread_limit), Timer() as validation_timer:
        scored = model.cross_validation(
            df=df,
            n_windows=num_validation_windows,
            h=h,
            id_col=series_col,
            time_col=time_col,
            target_col=target_col,
            step_size=step,
            static_features=[],
            refit=refit_every if refit_every is not None else False,
        ).rename(columns={"cutoff": "origin", "forecast": "prediction"})
    if not np.isfinite(scored["prediction"]).all():
        raise ValueError("Evaluation returned non-finite predictions.")
    if use_case.target_type in ("nonnegative_continuous", "count"):
        scored["prediction"] = scored["prediction"].clip(lower=0)
    expected = pd.MultiIndex.from_tuples(
        [
            (series, times[start - 1], time)
            for start in starts
            for series in series_ids
            for time in times[start : start + h]
        ],
        names=[series_col, "origin", time_col],
    )
    actual = pd.MultiIndex.from_frame(scored[[series_col, "origin", time_col]])
    if (
        actual.has_duplicates
        or len(actual) != len(expected)
        or not actual.difference(expected).empty
        or not np.isfinite(scored["prediction"]).all()
    ):
        raise ValueError("Evaluation returned invalid series or timestamps.")

    logger.info(
        "Rolling forecast cross-validation completed in %.3f seconds.",
        validation_timer.duration,
    )
    predictions = []
    for origin, window in scored.groupby("origin", sort=True):
        history_df = df.loc[df[time_col] <= origin]
        window = window.copy()
        baselines = []
        mase_scales: dict[str, float] = {}
        for series, series_history in history_df.groupby(series_col, sort=True):
            targets = series_history[target_col].to_numpy(dtype=float)
            season = targets[-season_length:]
            series_window = window.loc[window[series_col] == series].sort_values(
                time_col
            )
            baseline = series_window[[series_col, time_col]].copy()
            baseline["baseline"] = np.resize(season, h)
            baselines.append(baseline)
            mase_scales[series] = (
                float(
                    np.mean(np.abs(targets[season_length:] - targets[:-season_length]))
                )
                if len(targets) > season_length
                else 0.0
            )
        window = window.merge(
            pd.concat(baselines), on=[series_col, time_col], validate="one_to_one"
        )
        window["_mase_scale"] = window[series_col].map(mase_scales)
        if window["_mase_scale"].isna().any():
            raise ValueError("Could not calculate MASE scales for every series.")
        predictions.append(window)

    scored = pd.concat(predictions, ignore_index=True)

    metrics: dict[str, float | None] = {}
    for label in ("prediction", "baseline"):
        evaluation = evaluate_forecast(
            y_true=scored[target_col].to_numpy(dtype=float),
            predictions=scored[label].to_numpy(dtype=float),
            mase_scale=scored["_mase_scale"].to_numpy(dtype=float),
        )
        metrics[f"val_{label}_mae"] = evaluation.mae
        metrics[f"val_{label}_rmse"] = evaluation.rmse
        metrics[f"val_{label}_mean_error"] = evaluation.mean_error
        metrics[f"val_{label}_mase"] = evaluation.mase

    logger.info("Aggregate forecast and seasonal-naive baseline metrics: %s.", metrics)
    window_metrics = []
    for (origin, series), group in scored.groupby(["origin", series_col]):
        row: dict[str, Any] = {
            "origin": origin.isoformat(),
            "series_id": series,
        }
        for label in ("prediction", "baseline"):
            evaluation = evaluate_forecast(
                y_true=group[target_col].to_numpy(dtype=float),
                predictions=group[label].to_numpy(dtype=float),
                mase_scale=group["_mase_scale"].to_numpy(dtype=float),
            )
            row[f"{label}_mae"] = evaluation.mae
            row[f"{label}_rmse"] = evaluation.rmse
            row[f"{label}_mean_error"] = evaluation.mean_error
            row[f"{label}_mase"] = evaluation.mase
        window_metrics.append(row)

    scored = scored.drop(columns=["_mase_scale"])
    logger.info("Starting final forecast fit on all history.")
    with threadpool_limits(limits=thread_limit), Timer() as fit_timer:
        model.fit(
            df=df,
            id_col=series_col,
            time_col=time_col,
            target_col=target_col,
            static_features=[],
        )
    logger.info("Final forecast fit completed in %.3f seconds.", fit_timer.duration)
    return ForecastingTrainingResult(
        model=model,
        model_config=config,
        use_case=deepcopy(use_case),
        metrics=metrics,
        window_metrics=window_metrics,
        predictions=scored,
        cutoff=times[-1],
        min_history=min_history,
        season_length=season_length,
        series_ids=series_ids,
        features=features.model_copy(deep=True),
        feature_config=feature_config,
        training_seed=training_seed,
        model_seed=model_seed,
        fitted_rows=len(df),
        fitted_start=times[0],
        num_validation_windows=num_validation_windows,
        validation_step_size=step,
        refit_every=refit_every,
        tuning=tuning_result,
        early_stopping=early_stopping_info,
    )
