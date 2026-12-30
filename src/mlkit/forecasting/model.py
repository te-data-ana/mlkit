"""Construct MLForecast models with estimators from the shared catalog."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from mlkit.models.factory import create_model

if TYPE_CHECKING:
    from mlforecast import MLForecast

    from mlkit.config.forecasting import ForecastFeatures
    from mlkit.use_cases.forecasting import ForecastingUseCase


def create_forecast_model(
    use_case: ForecastingUseCase,
    model_alias: str,
    *,
    features: ForecastFeatures,
    model_params: Mapping[str, Any] | None = None,
    random_state: int | None = None,
    n_jobs: int | None = None,
    num_threads: int = 1,
) -> tuple[MLForecast, dict[str, Any]]:
    """Create an unfitted forecast model and its effective estimator settings.

    Args:
        use_case: Forecasting use case.
        model_alias: Key identifying the model family in ``MODEL_CATALOG``.
        features: Feature and target transform configuration.
        model_params: Parameter overrides applied on top of catalog defaults.
        random_state: Optional seed for estimators that support it.
        n_jobs: Optional job-count override for estimators that support it.
        num_threads: Thread count for MLForecast feature computation.

    Returns:
        Configured MLForecast instance and effective estimator settings.

    Raises:
        ValueError: If ``num_threads`` is not a positive integer.
    """
    if type(num_threads) is not int or num_threads < 1:
        raise ValueError("num_threads must be a positive integer.")
    from mlforecast import MLForecast

    model, config = create_model(
        task="regression",
        model_alias=model_alias,
        model_params=model_params,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    params, _ = features.compile()
    forecast = MLForecast(
        models={"forecast": model},
        freq=use_case.frequency,
        num_threads=num_threads,
        **params,
    )
    if set(features.fourier_feature_columns).intersection(forecast.ts.features):
        raise ValueError("Fourier feature names collide with forecast features.")
    return forecast, config
