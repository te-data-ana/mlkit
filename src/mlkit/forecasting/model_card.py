"""Collect forecast model-card facts and render them as Markdown."""

import json
from dataclasses import asdict, dataclass
from html import escape
from typing import Any

import pandas as pd

from mlkit.forecasting.training import ForecastingTrainingResult


@dataclass(frozen=True)
class ForecastModelCardContext:
    """Run identity and trained forecast used to build documentation."""

    result: ForecastingTrainingResult
    run_id: str
    run_name: str
    run_start: str
    model_uri: str
    model_name: str
    model_version: int | None
    dataset_name: str | None = None


def forecast_training_facts(context: ForecastModelCardContext) -> dict[str, Any]:
    """Collect actual forecasting run facts in a JSON-serializable snapshot.

    Args:
        context: Forecast result and MLflow identity.

    Returns:
        The facts used to generate the model card.
    """
    result = context.result
    use_case = result.use_case
    return {
        "run": {
            "id": context.run_id,
            "name": context.run_name,
            "start": context.run_start,
        },
        "model": {
            "name": context.model_name,
            "version": context.model_version,
            "uri": context.model_uri,
            "estimator": result.model_config["model_name"],
            "alias": result.model_config["model_alias"],
        },
        "use_case": {"name": use_case.name, "description": use_case.description},
        "data": {
            "dataset_name": context.dataset_name,
            "series_column": use_case.series_column,
            "time_column": use_case.time_column,
            "target_column": use_case.target_column,
            "target_type": use_case.target_type,
            "series_count": len(result.series_ids),
            "fitted_rows": result.fitted_rows,
            "fitted_start": result.fitted_start.isoformat(),
            "fitted_cutoff": result.cutoff.isoformat(),
        },
        "prediction": {
            "frequency": use_case.frequency,
            "horizon": use_case.horizon,
            "min_history": result.min_history,
            "season_length": result.season_length,
            "dynamic_features": list(use_case.dynamic_feature_columns),
            "fourier_features": list(result.features.fourier_feature_columns),
        },
        "training": {
            "features": result.feature_config,
            "training_seed": result.training_seed,
            "model_seed": result.model_seed,
            "tuning": asdict(result.tuning) if result.tuning is not None else None,
            "early_stopping": result.early_stopping,
        },
        "evaluation": {
            "num_windows": result.num_validation_windows,
            "step_size": result.validation_step_size,
            "refit_every": result.refit_every,
            "origins": sorted(
                pd.Timestamp(origin).isoformat()
                for origin in result.predictions["origin"].unique()
            ),
            "metrics": result.metrics,
        },
    }


def _cell(value: Any) -> str:
    if isinstance(value, (dict, list)):
        value = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)
    return escape(" ".join(str(value).splitlines())).replace("|", "&#124;")


def _table(rows: list[tuple[str, Any]]) -> str:
    return "\n".join(
        ["| Property | Value |", "|----------|-------|"]
        + [f"| {_cell(label)} | {_cell(value)} |" for label, value in rows]
    )


def build_forecast_model_card(facts: dict[str, Any]) -> str:
    """Render a forecasting model card from its machine-readable facts.

    Args:
        facts: Snapshot returned by ``forecast_training_facts``.

    Returns:
        A Markdown-formatted model card.
    """
    run = facts["run"]
    model = facts["model"]
    use_case = facts["use_case"]
    data = facts["data"]
    prediction = facts["prediction"]
    training = facts["training"]
    evaluation = facts["evaluation"]
    features = training["features"]
    metrics = evaluation["metrics"]

    metadata = _table(
        [
            ("MLflow Run ID", run["id"]),
            ("MLflow Run Name", run["name"]),
            ("MLflow Run Start", run["start"]),
            ("MLflow Model URI", model["uri"]),
            ("Model Name", model["name"]),
            (
                "Model Version",
                model["version"] if model["version"] is not None else "Not registered",
            ),
            ("Task", "forecasting"),
            ("Estimator Name", model["estimator"]),
            ("Estimator Alias", model["alias"]),
        ]
    )
    dataset = _table(
        [
            ("Dataset", data["dataset_name"] or "Not provided"),
            ("Series Column", data["series_column"]),
            ("Time Column", data["time_column"]),
            ("Target Column", data["target_column"]),
            ("Target Type", data["target_type"]),
            ("Series Count", data["series_count"]),
            ("Fitting Records", data["fitted_rows"]),
            ("Fitting Start", data["fitted_start"]),
            ("Fitting Cutoff", data["fitted_cutoff"]),
            ("Frequency", prediction["frequency"]),
            ("Forecast Horizon", prediction["horizon"]),
            ("Minimum History", prediction["min_history"]),
            ("Season Length", prediction["season_length"]),
        ]
    )
    feature_rows = _table(
        [
            ("Dynamic Covariates", prediction["dynamic_features"]),
            ("Fourier Feature Names", prediction["fourier_features"]),
            ("Lags", features["lags"]),
            ("Date Features", features["date_features"]),
            ("Lag Transforms", features["lag_transforms"]),
            ("Fourier Specifications", features.get("fourier", [])),
            ("Target Transforms", features["target_transforms"]),
            ("Training Seed", training["training_seed"]),
            ("Model Seed", training["model_seed"]),
        ]
    )
    rolling = _table(
        [
            ("Validation Windows", evaluation["num_windows"]),
            ("Step Size", evaluation["step_size"]),
            (
                "Refit Cadence",
                evaluation["refit_every"]
                if evaluation["refit_every"] is not None
                else "First origin only",
            ),
            ("Validation Origins", evaluation["origins"]),
        ]
    )
    metric_rows = []
    for label, key in (
        ("MAE", "mae"),
        ("RMSE", "rmse"),
        ("Mean Error", "mean_error"),
        ("MASE", "mase"),
    ):
        values = [metrics[f"val_{kind}_{key}"] for kind in ("prediction", "baseline")]
        formatted = [f"{value:.5f}" if value is not None else "N/A" for value in values]
        metric_rows.append(f"| {label} | {formatted[0]} | {formatted[1]} |")
    dynamic_note = (
        "Future values for all dynamic covariates are required for prediction."
        if prediction["dynamic_features"]
        else "No external future covariates are required."
    )
    clipping_note = (
        " Predictions are clipped to zero after inverse target transformations."
        if data["target_type"] in ("nonnegative_continuous", "count")
        else ""
    )
    tuning = (
        _table(
            [
                (key.replace("_", " ").capitalize(), value)
                for key, value in training["tuning"].items()
            ]
        )
        if training["tuning"] is not None
        else "Tuning was not enabled."
    )
    early_stopping = (
        _table(
            [
                (key.replace("_", " ").capitalize(), value)
                for key, value in training["early_stopping"].items()
            ]
        )
        if training["early_stopping"] is not None
        else "Early stopping was not enabled."
    )
    description = _cell(use_case["description"] or "No description provided.")
    return f"""# Model Card

## Use Case

{_cell(use_case["name"])}: {description}

## Model Metadata

{metadata}

## Training Dataset and Prediction Contract

{dataset}

The final model was fitted on all available training history. {dynamic_note}

## Features and Training

{feature_rows}

## Rolling Validation

{rolling}

Each validation window is one horizon long. Overlapping forecasts are counted
separately in aggregate metrics. There is no independent test window; selecting
a model using these results can make the reported performance optimistic.

| Metric | Model | Seasonal-naive baseline |
|--------|-------|-------------------------|
{chr(10).join(metric_rows)}

MAE, RMSE and mean error are on the original target scale; mean error is
prediction minus actual. MASE is dimensionless, scaled using history at each
origin, and is N/A if any scale is zero or unavailable.{clipping_note}

## Tuning

{tuning}

The tuning score is a selection score, not a validation metric.

## Early Stopping

{early_stopping}

## Related Artifacts

See `forecast/window_metrics.json`, `forecast/features.json`,
`forecast/contract.json`, `forecast/early_stopping.json` and
`forecast/validation/` for details.
"""
