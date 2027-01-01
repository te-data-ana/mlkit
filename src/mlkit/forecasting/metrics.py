"""Point-forecast evaluation against observed values and history scales."""

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel

from mlkit.common.metric_types import (
    NonNegativeRoundedFloat,
    NonNegativeRoundedFloat2,
    RoundedFloat,
)


class ForecastingEvaluation(BaseModel):
    """Point-forecast error metrics for a scored forecast cohort."""

    mae: NonNegativeRoundedFloat2
    rmse: NonNegativeRoundedFloat2
    mean_error: RoundedFloat
    mase: NonNegativeRoundedFloat | None


def evaluate_forecast(
    y_true: ArrayLike,
    predictions: ArrayLike,
    *,
    mase_scale: ArrayLike,
) -> ForecastingEvaluation:
    """Evaluate point forecasts, including MASE scaled by training history.

    Args:
        y_true: Ground-truth values for one or more forecast points.
        predictions: Forecast values aligned with ``y_true``.
        mase_scale: Mean absolute seasonal-naive error computed from training
            history. May be a scalar or one scale per forecast point.

    Returns:
        ForecastingEvaluation with MAE, RMSE, signed mean error, and MASE.
        MASE is ``None`` if any supplied scaling value is zero.

    Raises:
        ValueError: If inputs are empty, misaligned, non-finite, or contain
            negative MASE scales.
    """
    targets = np.asarray(y_true, dtype=float)
    values = np.asarray(predictions, dtype=float)
    scales = np.asarray(mase_scale, dtype=float)
    if (
        targets.ndim != 1
        or values.shape != targets.shape
        or not len(targets)
        or not np.isfinite(targets).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "Forecast targets and predictions must be finite, nonempty, "
            "one-dimensional arrays with matching shapes."
        )
    if scales.ndim == 0:
        scales = np.full(len(targets), float(scales))
    if (
        scales.shape != targets.shape
        or not np.isfinite(scales).all()
        or (scales < 0).any()
    ):
        raise ValueError(
            "MASE scales must be finite, non-negative, and match forecast rows."
        )

    errors = values - targets
    with np.errstate(over="ignore", invalid="ignore"):
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        mean_error = float(np.mean(errors))
        mase = float(np.mean(np.abs(errors) / scales)) if (scales > 0).all() else None
    if not np.isfinite([mae, rmse, mean_error]).all() or (
        mase is not None and not np.isfinite(mase)
    ):
        raise ValueError("Forecast metrics must be finite.")
    return ForecastingEvaluation(
        mae=mae,
        rmse=rmse,
        mean_error=mean_error,
        mase=mase,
    )
