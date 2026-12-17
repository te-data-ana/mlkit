"""Leakage-free rolling training and evaluation of forecast models."""

from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from mlforecast import MLForecast
from pandas.tseries.frequencies import to_offset

from mlkit.config.forecasting import ForecastFeatures
from mlkit.evaluation import evaluate_forecast
from mlkit.models.factory import create_forecast_model
from mlkit.use_cases.forecasting import ForecastingUseCase


@dataclass
class ForecastingTrainingResult:
    """A fitted forecast and its rolling and held-out evaluation."""

    model: MLForecast
    model_config: dict[str, Any]
    use_case: ForecastingUseCase
    metrics: dict[str, float | None]
    window_metrics: list[dict[str, Any]]
    predictions: pd.DataFrame
    cutoff: pd.Timestamp
    min_history: int
    series_ids: tuple[str, ...]
    feature_config: dict[str, Any]


def predict_forecast(
    model: MLForecast,
    use_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    *,
    min_history: int,
    series_ids: tuple[str, ...],
) -> pd.DataFrame:
    """Predict the configured horizon from explicit, validated observed history.

    Args:
        model: Fitted forecast model.
        use_case: Forecasting use case.
        history_df: Observed history DataFrame used for prediction.
        min_history: Required observations per series.
        series_ids: IDs of series to predict.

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

    # MLForecast refits transforms on new_df; keep the fitted model unchanged.
    prediction_model = copy(model)
    prediction_model.ts = copy(model.ts)
    prediction_model.ts.lag_transforms = deepcopy(model.ts.lag_transforms)
    prediction_model.ts.target_transforms = deepcopy(model.ts.target_transforms)
    forecasts = prediction_model.predict(h=use_case.horizon, new_df=history_df)
    forecasts = forecasts.rename(columns={"forecast": "prediction"})
    columns = [use_case.series_column, use_case.time_column, "prediction"]
    if set(forecasts.columns) != set(columns):
        raise ValueError("Forecast model returned unexpected columns.")
    expected = pd.MultiIndex.from_product(
        [
            series_ids,
            pd.date_range(
                start=ends.iloc[0]
                + pd.Timedelta(to_offset(use_case.frequency).nanos, unit="ns"),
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
    features: ForecastFeatures,
    model_params: Mapping[str, Any] | None = None,
    random_state: int = 42,
    n_jobs: int = 1,
    num_validation_windows: int = 3,
) -> ForecastingTrainingResult:
    """Train at rolling origins and evaluate once on an untouched final window.

    Args:
        use_case: Forecasting use case.
        df: DataFrame used to fit and evaluate the forecast model.
        model_alias: Model to use.
        min_history: Required observations per series at prediction time.
        features: Feature and target transform configuration.
        model_params: Model parameters.
        random_state: Seed.
        n_jobs: Parallel jobs.
        num_validation_windows: Number of validation windows.

    Returns:
        Training result with forecasts and metrics.

    Raises:
        ValueError: If training DataFrame is invalid, e.g. too short, missing series, or inconsistent grid.
        ValueError: If model creation or fitting fails.
        ValueError: If forecast fails or returns invalid series or timestamps.
    """
    if type(num_validation_windows) is not int or num_validation_windows < 1:
        raise ValueError("Validation windows must be a positive integer.")
    if type(min_history) is not int or min_history < 1:
        raise ValueError("Minimum forecast history must be a positive integer.")
    features.validate_history(min_history)
    _, feature_config = features.compile()
    feature_config["freq"] = use_case.frequency

    required_history = max(min_history + 1, use_case.horizon)
    df = use_case.validate(df, min_history=required_history)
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
    if len(times) < required_history + (num_validation_windows + 1) * h:
        raise ValueError(
            "Insufficient history for lag features and evaluation windows."
        )

    predictions = []
    cutoff = times[0]
    model, config = create_forecast_model(
        use_case,
        model_alias,
        features=features,
        model_params=model_params,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    for window in range(num_validation_windows + 1):
        start = len(times) - (num_validation_windows + 1 - window) * h
        cutoff = times[start - 1]
        history_df = df.loc[df[time_col] <= cutoff]
        observed_df = df.loc[
            df[time_col].isin(times[start : start + h]),
            [series_col, time_col, target_col],
        ]
        model.fit(
            df=history_df,
            id_col=series_col,
            time_col=time_col,
            target_col=target_col,
            static_features=[],
        )
        forecast = predict_forecast(
            model=model,
            use_case=use_case,
            history_df=history_df,
            min_history=min_history,
            series_ids=series_ids,
        )
        baseline = history_df.groupby(series_col, sort=True).tail(h).copy()
        baseline[time_col] = baseline[time_col] + h * pd.Timedelta(
            to_offset(use_case.frequency).nanos, unit="ns"
        )
        baseline = baseline.rename(columns={target_col: "baseline"})
        scored = forecast.merge(
            observed_df, on=[series_col, time_col], validate="one_to_one"
        )
        scored = scored.merge(
            baseline, on=[series_col, time_col], validate="one_to_one"
        )
        if len(scored) != len(series_ids) * h:
            raise ValueError("Evaluation window is incomplete.")
        mase_scales = {}
        for series, series_history in history_df.groupby(series_col, sort=True):
            targets = series_history[target_col].to_numpy(dtype=float)
            mase_scales[series] = (
                float(np.mean(np.abs(targets[h:] - targets[:-h])))
                if len(targets) > h
                else 0.0
            )
        scored["_mase_scale"] = scored[series_col].map(mase_scales)
        if scored["_mase_scale"].isna().any():
            raise ValueError("Could not calculate MASE scales for every series.")
        scored["origin"] = cutoff
        scored["split"] = "test" if window == num_validation_windows else "validation"
        predictions.append(scored)

    scored = pd.concat(predictions, ignore_index=True)

    metrics: dict[str, float | None] = {}
    for split, group in scored.groupby("split"):
        for label in ("prediction", "baseline"):
            evaluation = evaluate_forecast(
                y_true=group[target_col].to_numpy(dtype=float),
                predictions=group[label].to_numpy(dtype=float),
                mase_scale=group["_mase_scale"].to_numpy(dtype=float),
            )
            metrics[f"{split}_{label}_mae"] = evaluation.mae
            metrics[f"{split}_{label}_rmse"] = evaluation.rmse
            metrics[f"{split}_{label}_mean_error"] = evaluation.mean_error
            metrics[f"{split}_{label}_mase"] = evaluation.mase

    window_metrics = []
    for (split, origin, series), group in scored.groupby(
        ["split", "origin", series_col]
    ):
        row: dict[str, Any] = {
            "split": split,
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
    return ForecastingTrainingResult(
        model=model,
        model_config=config,
        use_case=deepcopy(use_case),
        metrics=metrics,
        window_metrics=window_metrics,
        predictions=scored,
        cutoff=cutoff,
        min_history=min_history,
        series_ids=series_ids,
        feature_config=feature_config,
    )
