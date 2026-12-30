"""Shared entry point for evaluating tabular models."""

from typing import Literal

from numpy.typing import ArrayLike

from mlkit.classification import metrics as classification_metrics
from mlkit.regression import metrics as regression_metrics

__all__ = ["evaluate_model"]


def evaluate_model(
    y_true: ArrayLike,
    predictions: ArrayLike,
    *,
    task: Literal["classification", "regression"],
    threshold: float | None = None,
    classes: tuple[int, ...] | None = None,
    calibration_bins: int = 10,
    fit_time_sec: float | None = None,
    pred_time_sec: float | None = None,
) -> classification_metrics.ModelEvaluation | regression_metrics.RegressionEvaluation:
    """Evaluate task-specific predictions on a held-out cohort.

    Classification predictions are positive-class probabilities for binary
    tasks and class-aligned probability matrices for multiclass tasks.
    Regression predictions are finite continuous values.

    Args:
        y_true: True labels.
        predictions: Model predictions.
        task: "classification" or "regression".
        threshold: Binary threshold if applicable.
        classes: Classes for multiclass tasks.
        calibration_bins: Bins for calibration error.
        fit_time_sec: Training time.
        pred_time_sec: Prediction time.

    Returns:
        ModelEvaluation or RegressionEvaluation.
    """
    if task == "regression":
        if threshold is not None or classes is not None:
            raise ValueError(
                "Regression evaluation does not use classes or a threshold."
            )
        return regression_metrics.evaluate_regression(
            y_true,
            predictions,
            fit_time_sec=fit_time_sec,
            pred_time_sec=pred_time_sec,
        )
    if task == "classification":
        return classification_metrics.evaluate_classifier(
            y_true,
            predictions,
            threshold=threshold,
            classes=classes,
            calibration_bins=calibration_bins,
            fit_time_sec=fit_time_sec,
            pred_time_sec=pred_time_sec,
        )
    raise ValueError(f"Unknown evaluation task '{task}'.")
