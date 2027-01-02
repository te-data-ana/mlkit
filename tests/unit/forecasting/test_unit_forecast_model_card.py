"""Test forecasting model card generation."""

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd

from mlkit.config.forecasting import ForecastFeatures
from mlkit.forecasting.model_card import (
    ForecastModelCardContext,
    build_forecast_model_card,
    forecast_training_facts,
)
from mlkit.use_cases import ForecastingUseCase


def test_forecast_model_card_facts_and_rendering(
    forecast_case: ForecastingUseCase,
) -> None:
    result = SimpleNamespace(
        use_case=forecast_case,
        model_config={"model_alias": "ridge", "model_name": "Ridge"},
        min_history=12,
        season_length=6,
        series_ids=("a", "b"),
        cutoff=pd.Timestamp("2026-01-31"),
        fitted_rows=200,
        fitted_start=pd.Timestamp("2025-01-01"),
        features=ForecastFeatures(
            lags=[1, 6],
            date_features=["hour"],
            target_transforms=[{"name": "LocalStandardScaler"}],
        ),
        feature_config={
            "lags": [1, 6],
            "date_features": ["hour"],
            "lag_transforms": {},
            "fourier": [],
            "target_transforms": [{"name": "LocalStandardScaler"}],
        },
        training_seed=42,
        model_seed=43,
        tuning=None,
        early_stopping=None,
        num_validation_windows=3,
        validation_step_size=6,
        refit_every=None,
        predictions=pd.DataFrame(
            {"origin": pd.to_datetime(["2026-01-01", "2026-01-07"])}
        ),
        metrics={
            "val_prediction_mae": 1.25,
            "val_baseline_mae": 2.5,
            "val_prediction_rmse": 1.75,
            "val_baseline_rmse": 3.0,
            "val_prediction_mean_error": 0.25,
            "val_baseline_mean_error": -0.5,
            "val_prediction_mase": None,
            "val_baseline_mase": 1.1,
        },
    )
    context = ForecastModelCardContext(
        result=result,
        run_id="run|1",
        run_name="forecast",
        run_start="2026-01-31T10:00:00+00:00",
        model_uri="models:/forecast",
        model_name="sample-forecast",
        model_version=4,
        dataset_name="history|<main>",
    )

    facts = forecast_training_facts(context)
    card = build_forecast_model_card(facts)

    assert facts["model"]["version"] == 4
    assert facts["data"]["series_count"] == 2
    assert facts["evaluation"]["origins"] == [
        "2026-01-01T00:00:00",
        "2026-01-07T00:00:00",
    ]
    assert "| MLflow Run ID | run&#124;1 |" in card
    assert "| Dataset | history&#124;&lt;main&gt; |" in card
    assert "| MASE | N/A | 1.10000 |" in card
    assert "| Refit Cadence | First origin only |" in card


def test_forecast_model_card_dynamic_and_continuous_notes(
    forecast_case: ForecastingUseCase,
) -> None:
    dynamic_case = replace(
        forecast_case,
        dynamic_features=__import__(
            "tests.support.forecasting",
            fromlist=["ForecastOracleWeather"],
        ).ForecastOracleWeather,
        target_type="count",
    )
    result = SimpleNamespace(
        use_case=dynamic_case,
        model_config={"model_alias": "linreg", "model_name": "LinearRegression"},
        min_history=12,
        season_length=6,
        series_ids=("a",),
        cutoff=pd.Timestamp("2026-01-31"),
        fitted_rows=100,
        fitted_start=pd.Timestamp("2026-01-01"),
        features=ForecastFeatures(lags=[1]),
        feature_config={
            "lags": [1],
            "date_features": [],
            "lag_transforms": {},
            "fourier": [],
            "target_transforms": [],
        },
        training_seed=42,
        model_seed=42,
        tuning=None,
        early_stopping={"enabled": True, "best_iteration": 12},
        num_validation_windows=1,
        validation_step_size=6,
        refit_every=1,
        predictions=pd.DataFrame({"origin": pd.to_datetime(["2026-01-31"])}),
        metrics={
            "val_prediction_mae": 1.0,
            "val_baseline_mae": 2.0,
            "val_prediction_rmse": 1.5,
            "val_baseline_rmse": 2.5,
            "val_prediction_mean_error": 0.0,
            "val_baseline_mean_error": 0.5,
            "val_prediction_mase": 0.5,
            "val_baseline_mase": 1.0,
        },
    )
    context = ForecastModelCardContext(
        result=result,
        run_id="run",
        run_name="forecast",
        run_start="2026-01-31",
        model_uri="models:/forecast",
        model_name="sample",
        model_version=None,
    )

    card = build_forecast_model_card(forecast_training_facts(context))

    assert "Future values for all dynamic covariates are required" in card
    assert "Predictions are clipped to zero" in card
    assert "Tuning was not enabled." in card
    assert "Best iteration" in card
