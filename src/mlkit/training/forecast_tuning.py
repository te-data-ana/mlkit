"""Optuna tuning for rolling forecasts."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
from joblib import effective_n_jobs
from mlforecast.auto import AutoMLForecast, AutoModel
from threadpoolctl import threadpool_limits

from mlkit.config.forecasting import ForecastFeatures
from mlkit.config.schemas import TuningConfig
from mlkit.config.seeds import resolve_seed
from mlkit.models.catalog import MODEL_CATALOG
from mlkit.models.factory import create_model
from mlkit.training.tuning import _suggest_parameters
from mlkit.use_cases.forecasting import ForecastingUseCase

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ForecastTuningResult:
    """Selected estimator parameters and tuning provenance."""

    best_params: dict[str, Any]
    best_score: float
    metric: str
    n_trials: int
    n_splits: int
    random_state: int
    model_random_state: int
    cutoff: str


def tune_forecast(
    use_case: ForecastingUseCase,
    df: pd.DataFrame,
    *,
    model_alias: str,
    model_params: Mapping[str, Any] | None,
    features: ForecastFeatures,
    tuning: TuningConfig,
    random_state: int,
    n_jobs: int,
    step_size: int,
    refit_every: int | None,
    model_random_state: int | None = None,
) -> ForecastTuningResult:
    """Select regression parameters using rolling windows on earlier history.

    Args:
        use_case: Forecasting data and horizon contract.
        df: Validated history ending before the first outer validation window.
        model_alias: Regression model catalog key.
        model_params: Fixed estimator parameters.
        features: Forecast feature configuration.
        tuning: Tuning settings.
        random_state: Sampler seed and default estimator seed.
        n_jobs: Total CPU job budget for parallel trials.
        step_size: Distance between tuning origins.
        refit_every: Refit interval, or None to fit only at the first origin.
        model_random_state: Optional independent estimator seed.

    Returns:
        Selected parameters and optimization metadata.

    Raises:
        ValueError: If the model or objective is unsupported or scores are invalid.
    """
    model_seed = resolve_seed(random_state, model_random_state)
    if type(n_jobs) is not int or n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs must be a positive integer or -1.")
    effective_jobs = effective_n_jobs(n_jobs)
    if tuning.metric != "mae":
        raise ValueError("Forecast tuning metric must be mae.")
    entry = MODEL_CATALOG.get(model_alias, {}).get("regression")
    if entry is None:
        raise ValueError(f"Model '{model_alias}' does not support task 'regression'.")
    search_space = entry.get("search_space")
    if not search_space:
        raise ValueError(
            f"Model '{model_alias}' does not define an Optuna search space."
        )

    estimator, _ = create_model(
        task="regression",
        model_alias=model_alias,
        model_params=model_params,
        random_state=model_seed,
        n_jobs=1,
    )

    def loss(validation: pd.DataFrame, train_df: pd.DataFrame) -> float:
        del train_df
        targets = validation[use_case.target_column].to_numpy(dtype=float)
        predictions = validation["model"].to_numpy(dtype=float)
        if (
            targets.ndim != 1
            or not len(targets)
            or predictions.shape != targets.shape
            or not np.isfinite(targets).all()
            or not np.isfinite(predictions).all()
        ):
            raise ValueError("Forecast tuning returned invalid predictions or targets.")
        if use_case.target_type in ("nonnegative_continuous", "count"):
            predictions = np.maximum(predictions, 0)
        score = float(np.mean(np.abs(targets - predictions)))
        if not np.isfinite(score):
            raise ValueError("Forecast tuning MAE must be finite.")
        return score

    auto = AutoMLForecast(
        models={
            "forecast": AutoModel(
                model=estimator,
                config=lambda trial: _suggest_parameters(
                    trial, search_space=search_space
                ),
            )
        },
        freq=use_case.frequency,
        init_config=lambda _trial: features.compile()[0],
        fit_config=lambda _trial: {"static_features": []},
        num_threads=1,
    )
    logger.info(
        "Starting forecast tuning for '%s': %d trials, %d windows, metric %s.",
        model_alias,
        tuning.n_trials,
        tuning.n_splits,
        tuning.metric,
    )
    with threadpool_limits(limits=1):
        auto.fit(
            df=df,
            n_windows=tuning.n_splits,
            h=use_case.horizon,
            num_samples=tuning.n_trials,
            step_size=step_size,
            refit=refit_every if refit_every is not None else False,
            loss=loss,
            id_col=use_case.series_column,
            time_col=use_case.time_column,
            target_col=use_case.target_column,
            study_kwargs={"sampler": optuna.samplers.TPESampler(seed=random_state)},
            optimize_kwargs={"n_jobs": effective_jobs},
        )
    study = auto.results_["forecast"]
    score = float(study.best_value)
    if not np.isfinite(score):
        raise ValueError("Forecast tuning did not produce a finite best MAE.")
    result = ForecastTuningResult(
        best_params=dict(study.best_params),
        best_score=score,
        metric=tuning.metric,
        n_trials=tuning.n_trials,
        n_splits=tuning.n_splits,
        random_state=random_state,
        model_random_state=model_seed,
        cutoff=pd.Timestamp(df[use_case.time_column].max()).isoformat(),
    )
    logger.info(
        "Forecast tuning completed: MAE=%s, params=%s.", score, result.best_params
    )
    return result
