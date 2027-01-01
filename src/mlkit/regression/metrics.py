"""Evaluation of continuous regression predictions."""

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from mlkit.common.metric_types import NonNegativeRoundedFloat2, RoundedFloat


class RegressionEvaluation(BaseModel):
    """Regression metrics and optional execution timings."""

    mae: NonNegativeRoundedFloat2
    rmse: NonNegativeRoundedFloat2
    r2: RoundedFloat
    fit_time_sec: NonNegativeRoundedFloat2 | None
    pred_time_sec: NonNegativeRoundedFloat2 | None


def evaluate_regression(
    y_true: ArrayLike,
    predictions: ArrayLike,
    *,
    fit_time_sec: float | None = None,
    pred_time_sec: float | None = None,
) -> RegressionEvaluation:
    """Evaluate one finite numeric prediction per held-out regression row.

    Args:
        y_true: Ground-truth target values.
        predictions: Continuous model predictions.
        fit_time_sec: Optional model fitting time in seconds.
        pred_time_sec: Optional prediction time in seconds.

    Returns:
        Regression error metrics and execution timings.

    Raises:
        ValueError: If fewer than two rows are given or predictions are invalid.
    """
    values = np.asarray(predictions, dtype=float)
    targets = np.asarray(y_true, dtype=float)
    if values.shape != (len(targets),) or not np.isfinite(values).all():
        raise ValueError("Regression predictions must be finite and match input rows.")
    if len(targets) < 2:
        raise ValueError("Regression evaluation requires at least two test rows.")
    return RegressionEvaluation(
        mae=float(mean_absolute_error(targets, values)),
        rmse=float(root_mean_squared_error(targets, values)),
        r2=float(r2_score(targets, values, force_finite=False)),
        fit_time_sec=fit_time_sec,
        pred_time_sec=pred_time_sec,
    )
