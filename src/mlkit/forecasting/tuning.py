"""Optuna tuning for rolling forecasts."""

import logging
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from joblib import effective_n_jobs
from mlforecast.auto import AutoMLForecast, AutoModel
from mlforecast.lgb_cv import LightGBMCV
from sklearn.base import BaseEstimator
from threadpoolctl import threadpool_limits
from utilsforecast.processing import backtest_splits

from mlkit.config.forecasting import ForecastFeatures
from mlkit.config.seeds import resolve_seed
from mlkit.config.tuning import TuningConfig
from mlkit.forecasting.config import ForecastEarlyStoppingConfig
from mlkit.models.catalog import MODEL_CATALOG
from mlkit.models.factory import create_model
from mlkit.tuning.optuna import suggest_parameters
from mlkit.use_cases.forecasting import ForecastingUseCase

logger = logging.getLogger("mlkit.training.forecast_tuning")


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
    early_stopping: dict[str, Any] | None = None


@dataclass(frozen=True)
class ForecastIterationSelection:
    """Selected LightGBM iteration and its stopping-window score."""

    best_iteration: int
    best_score: float
    n_estimators_cap: int


def _forecast_mae(targets: Any, predictions: Any, *, clip_predictions: bool) -> float:
    """Compute MAE for forecast predictions.

    Args:
        targets: True values.
        predictions: Forecasted values.
        clip_predictions: Whether to clip predictions at 0.

    Returns:
        MAE score.

    Raises:
        ValueError: If inputs are invalid or score is not finite.
    """
    targets = np.asarray(targets, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if (
        targets.ndim != 1
        or not len(targets)
        or predictions.shape != targets.shape
        or not np.isfinite(targets).all()
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Forecast tuning returned invalid predictions or targets.")
    if clip_predictions:
        predictions = np.maximum(predictions, 0)
    score = float(np.mean(np.abs(targets - predictions)))
    if not np.isfinite(score):
        raise ValueError("Forecast tuning MAE must be finite.")
    return score


def _forecast_mae_metric(
    use_case: ForecastingUseCase,
) -> Callable[..., float]:
    """Create the MAE metric used to select forecast LightGBM iterations.

    Args:
        use_case: Forecast contract determining whether predictions are clipped.

    Returns:
        Metric callable accepting targets, predictions, series IDs, and dates.
    """

    def metric(targets: Any, predictions: Any, ids: Any, dates: Any) -> float:
        del ids, dates
        clip = use_case.target_type in ("nonnegative_continuous", "count")
        return _forecast_mae(
            targets=targets,
            predictions=predictions,
            clip_predictions=clip,
        )

    return metric


def _lightgbm_params(
    estimator: BaseEstimator, model_params: Mapping[str, Any] | None
) -> tuple[dict[str, Any], int]:
    """Translate the configured sklearn estimator into native booster settings.

    Args:
        estimator: The sklearn estimator.
        model_params: User-specified model parameters.

    Returns:
        Native LightGBM parameters and n_estimators cap.

    Raises:
        ValueError: If parameters are invalid.
    """
    forbidden = {
        "early_stopping",
        "early_stopping_round",
        "early_stopping_rounds",
        "early_stopping_min_delta",
        "n_iter_no_change",
        "first_metric_only",
        "num_iterations",
        "num_iteration",
        "num_iteration_predict",
        "num_boost_round",
        "num_round",
        "num_rounds",
        "num_tree",
        "num_trees",
        "n_iter",
        "nrounds",
        "max_iter",
        "num_threads",
        "num_thread",
        "nthread",
        "nthreads",
        "n_jobs",
        "seed",
        "random_seed",
    }
    conflicts = forbidden.intersection(model_params or {})
    if conflicts:
        raise ValueError(
            "Forecast LightGBM early stopping conflicts with model parameters: "
            + ", ".join(sorted(conflicts))
        )
    params = estimator.get_params(deep=False)
    cap = params.pop("n_estimators")
    if type(cap) is not int or cap < 1:
        raise ValueError("LightGBM n_estimators must be a positive integer.")
    if str(params.get("boosting_type", "")).lower() == "dart" or any(
        str(params.get(alias, "")).lower() == "dart" for alias in ("boosting", "boost")
    ):
        raise ValueError("Forecast LightGBM early stopping does not support dart.")
    if callable(params.get("objective")) or params.get("class_weight") is not None:
        raise ValueError(
            "Forecast LightGBM early stopping does not support callable objectives "
            "or class weights."
        )
    for key in ("importance_type", "class_weight", "n_jobs"):
        params.pop(key, None)
    return {key: value for key, value in params.items() if value is not None}, cap


def _setup_lightgbm_cv(
    cv: LightGBMCV,
    *,
    df: pd.DataFrame,
    use_case: ForecastingUseCase,
    n_windows: int,
    step_size: int,
    params: dict[str, Any],
    metric: Callable[..., float],
) -> None:
    """Setup LightGBM CV with backtest splits.

    Args:
        cv: LightGBM CV object.
        df: Input dataframe.
        use_case: Forecasting use case.
        n_windows: Number of backtest windows.
        step_size: Step size for backtest.
        params: LightGBM parameters.
        metric: Metric function.
    """
    # LightGBMCV.setup constructs datasets before passing their parameters,
    # which can filter features using the wrong min_child_samples or bin settings.
    cv.weights = np.full(n_windows, 1 / n_windows)
    cv.metric_fn = metric
    cv.h = use_case.horizon
    cv.id_col = use_case.series_column
    cv.time_col = use_case.time_column
    cv.target_col = use_case.target_column
    cv.params = params
    cv.items = []
    splits = backtest_splits(
        df,
        n_windows=n_windows,
        h=cv.h,
        id_col=cv.id_col,
        time_col=cv.time_col,
        freq=cv.ts.freq,
        step_size=step_size,
    )
    booster_params = params | {"num_threads": 1}
    for _, train, valid in splits:
        ts = deepcopy(cv.ts)
        prepared = ts.fit_transform(
            data=train,
            id_col=cv.id_col,
            time_col=cv.time_col,
            target_col=cv.target_col,
            static_features=[],
        )
        dataset = lgb.Dataset(
            data=prepared.drop(columns=[cv.id_col, cv.time_col, cv.target_col]),
            label=prepared[cv.target_col],
            params=booster_params,
        ).construct()
        booster = lgb.Booster(params=booster_params, train_set=dataset)
        booster.predict = partial(booster.predict, num_threads=1)
        cv.items.append((ts, booster, valid))


def _lightgbm_study(
    *,
    use_case: ForecastingUseCase,
    df: pd.DataFrame,
    features: ForecastFeatures,
    tuning: TuningConfig,
    stopping: ForecastEarlyStoppingConfig,
    estimator: BaseEstimator,
    model_params: Mapping[str, Any] | None,
    search_space: dict[str, dict[str, Any]],
    random_state: int,
    n_jobs: int,
    step_size: int,
) -> tuple[optuna.Study, int]:
    """Tune LightGBM forecast model using Optuna.

    Args:
        use_case: Forecasting use case.
        df: Input dataframe.
        features: Forecast features.
        tuning: Tuning config.
        stopping: Early stopping config.
        estimator: Model estimator.
        model_params: Model parameters.
        search_space: Hyperparameter search space.
        random_state: Random seed.
        n_jobs: Number of parallel jobs.
        step_size: Step size for backtest.

    Returns:
        Study and best iteration.
    """
    params, cap = _lightgbm_params(estimator, model_params)

    metric = _forecast_mae_metric(use_case)

    def objective(trial: optuna.Trial) -> float:
        """Evaluate sampled parameters by rolling LightGBM cross-validation.

        Args:
            trial: Optuna trial used to sample and report parameters.

        Returns:
            Best rolling validation MAE for the trial.
        """
        sampled = suggest_parameters(trial, search_space=search_space)
        cv = LightGBMCV(freq=use_case.frequency, num_threads=1, **features.compile()[0])
        # LightGBMCV otherwise assigns every host CPU to each trial's booster.
        cv.bst_threads = 1
        cv.ts.num_threads = 1
        _setup_lightgbm_cv(
            cv,
            df=df,
            use_case=use_case,
            n_windows=tuning.n_splits,
            step_size=step_size,
            params=params | sampled,
            metric=metric,
        )

        def report(score: float, evaluation: int) -> None:
            trial.report(score, step=evaluation)
            if trial.should_prune():
                raise optuna.TrialPruned()

        best_score, best_iteration = _select_lightgbm_iterations(
            cv,
            cap=cap,
            stopping=stopping,
            on_evaluation=report,
        )
        trial.set_user_attr("best_iteration", best_iteration)
        return best_score

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state)
    )
    study.optimize(objective, n_trials=tuning.n_trials, n_jobs=n_jobs)
    return study, cap


def _select_lightgbm_iterations(
    cv: LightGBMCV,
    *,
    cap: int,
    stopping: ForecastEarlyStoppingConfig,
    on_evaluation: Callable[[float, int], None] | None = None,
) -> tuple[float, int]:
    """Choose the best iteration from rolling forecast MAE evaluations.

    Args:
        cv: LightGBM cross-validation object.
        cap: Maximum iterations.
        stopping: Early stopping config.
        on_evaluation: Callback for each evaluation.

    Returns:
        Best score and iteration.

    Raises:
        ValueError: If score is invalid.
    """
    history: list[float] = []
    best_score = float("inf")
    best_iteration = 0
    rounds = 0
    while rounds < cap:
        increment = min(stopping.eval_every, cap - rounds)
        score = float(cv.partial_fit(increment))
        if not np.isfinite(score) or score < 0:
            raise ValueError("Forecast tuning MAE must be finite and nonnegative.")
        rounds += increment
        history.append(score)
        if score < best_score:
            best_score, best_iteration = score, rounds
        if on_evaluation is not None:
            on_evaluation(score, len(history) - 1)
        if best_score == 0:
            break
        if len(history) > stopping.early_stopping_evals:
            previous = history[-stopping.early_stopping_evals - 1]
            if 1 - score / previous < stopping.early_stopping_pct:
                break
    return best_score, best_iteration


def select_forecast_iterations(
    *,
    use_case: ForecastingUseCase,
    df: pd.DataFrame,
    features: ForecastFeatures,
    model_params: Mapping[str, Any] | None,
    stopping: ForecastEarlyStoppingConfig,
    n_windows: int,
    random_state: int,
    step_size: int,
) -> ForecastIterationSelection:
    """Select a fixed-parameter LightGBM iteration on earlier forecast history.

    Args:
        use_case: Forecast target and series contract.
        df: History strictly before the first outer validation window.
        features: Forecast feature configuration.
        model_params: Fixed LightGBM parameters, including the iteration cap.
        stopping: Early-stopping controls.
        n_windows: Number of rolling stopping windows.
        random_state: Estimator seed.
        step_size: Distance between stopping origins.

    Returns:
        Best iteration, stopping score and configured iteration cap.

    Raises:
        ValueError: If LightGBM parameters or stopping scores are invalid.
    """
    estimator, _ = create_model(
        task="regression",
        model_alias="lgbm",
        model_params=model_params,
        random_state=random_state,
        n_jobs=1,
    )
    params, cap = _lightgbm_params(estimator, model_params)
    cv = LightGBMCV(freq=use_case.frequency, num_threads=1, **features.compile()[0])
    cv.bst_threads = 1
    cv.ts.num_threads = 1
    _setup_lightgbm_cv(
        cv,
        df=df,
        use_case=use_case,
        n_windows=n_windows,
        step_size=step_size,
        params=params,
        metric=_forecast_mae_metric(use_case),
    )
    with threadpool_limits(limits=1):
        best_score, best_iteration = _select_lightgbm_iterations(
            cv, cap=cap, stopping=stopping
        )
    return ForecastIterationSelection(
        best_iteration=best_iteration,
        best_score=best_score,
        n_estimators_cap=cap,
    )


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
    early_stopping: ForecastEarlyStoppingConfig | None = None,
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
        early_stopping: Forecast LightGBM stopping settings.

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
        return _forecast_mae(
            validation[use_case.target_column],
            validation["model"],
            clip_predictions=use_case.target_type
            in ("nonnegative_continuous", "count"),
        )

    stopping = early_stopping or ForecastEarlyStoppingConfig()
    logger.info(
        "Starting forecast tuning for '%s': %d trials, %d windows, metric %s.",
        model_alias,
        tuning.n_trials,
        tuning.n_splits,
        tuning.metric,
    )
    with threadpool_limits(limits=1):
        if model_alias == "lgbm" and stopping.enabled:
            logger.info("Using early stopping.")
            study, cap = _lightgbm_study(
                use_case=use_case,
                df=df,
                features=features,
                tuning=tuning,
                stopping=stopping,
                estimator=estimator,
                model_params=model_params,
                search_space=search_space,
                random_state=random_state,
                n_jobs=effective_jobs,
                step_size=step_size,
            )
        else:
            logger.info("Using AutoML.")
            auto = AutoMLForecast(
                models={
                    "forecast": AutoModel(
                        model=estimator,
                        config=lambda trial: suggest_parameters(
                            trial, search_space=search_space
                        ),
                    )
                },
                freq=use_case.frequency,
                init_config=lambda _trial: features.compile()[0],
                fit_config=lambda _trial: {"static_features": []},
                num_threads=1,
            )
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
    best_params = dict(study.best_params)
    stopping_info = None
    if model_alias == "lgbm" and stopping.enabled:
        best_iteration = study.best_trial.user_attrs["best_iteration"]
        best_params["n_estimators"] = best_iteration
        stopping_info = {
            **stopping.model_dump(),
            "n_estimators_cap": cap,
            "best_iteration": best_iteration,
            "best_score": score,
            "metric": "mae",
            "n_windows": tuning.n_splits,
        }
    result = ForecastTuningResult(
        best_params=best_params,
        best_score=score,
        metric=tuning.metric,
        n_trials=tuning.n_trials,
        n_splits=tuning.n_splits,
        random_state=random_state,
        model_random_state=model_seed,
        cutoff=pd.Timestamp(df[use_case.time_column].max()).isoformat(),
        early_stopping=stopping_info,
    )
    logger.info(
        "Forecast tuning completed: MAE=%s, params=%s.", score, result.best_params
    )
    return result
