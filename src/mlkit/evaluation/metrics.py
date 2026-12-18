from dataclasses import dataclass
from time import perf_counter
from types import TracebackType
from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from pydantic import AfterValidator, BaseModel, Field
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

NonNegativeRoundedFloat = Annotated[
    float,
    Field(
        strict=True,
        ge=0,
        allow_inf_nan=False,
    ),
    AfterValidator(lambda v: round(v, 5)),
]


NonNegativeRoundedFloat2 = Annotated[
    float,
    Field(
        strict=True,
        ge=0,
        allow_inf_nan=False,
    ),
    AfterValidator(lambda v: round(v, 2)),
]


RoundedFloat = Annotated[
    float,
    Field(
        strict=True,
        allow_inf_nan=False,
    ),
    AfterValidator(lambda v: round(v, 5)),
]


def validate_and_align_probabilities(
    probabilities: ArrayLike,
    model_classes: ArrayLike,
    target_classes: tuple[int, ...],
) -> np.ndarray:
    """Validate and align model probabilities to the use-case class order.

    Args:
        probabilities: Model output probabilities.
        model_classes: Classes in the model output.
        target_classes: Expected class order.

    Returns:
        Aligned probability array.

    Raises:
        ValueError: If class labels, array shape, or probabilities are invalid.
    """
    array = np.asarray(probabilities, dtype=float)
    classes = np.asarray(model_classes)
    if (
        classes.ndim != 1
        or len(classes) != len(target_classes)
        or set(classes.tolist()) != set(target_classes)
        or array.ndim != 2
        or array.shape[1] != len(classes)
    ):
        raise ValueError(
            "Model probability columns must match all declared target classes."
        )
    if (
        not np.isfinite(array).all()
        or ((array < 0) | (array > 1)).any()
        or not np.allclose(array.sum(axis=1), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError(
            "Model probabilities must be finite, in [0, 1], and sum to one."
        )
    return array[
        :, [int(np.flatnonzero(classes == value)[0]) for value in target_classes]
    ]


@dataclass
class Timer:
    duration: float | None = None

    def __enter__(self) -> Self:
        """Start timing and return this context manager."""
        self._start = perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Store elapsed monotonic time when leaving the context."""
        self.duration = perf_counter() - self._start


class ModelEvaluation(BaseModel):
    """Ranking, classification, calibration, and timing metrics."""

    roc_auc: NonNegativeRoundedFloat
    pr_auc: NonNegativeRoundedFloat
    accuracy: NonNegativeRoundedFloat
    precision: NonNegativeRoundedFloat
    recall: NonNegativeRoundedFloat
    f1: NonNegativeRoundedFloat
    brier_score: NonNegativeRoundedFloat
    calibration_error: NonNegativeRoundedFloat
    fit_time_sec: NonNegativeRoundedFloat2 | None
    pred_time_sec: NonNegativeRoundedFloat2 | None


class RegressionEvaluation(BaseModel):
    """Regression metrics and optional execution timings."""

    mae: NonNegativeRoundedFloat2
    rmse: NonNegativeRoundedFloat2
    r2: RoundedFloat
    fit_time_sec: NonNegativeRoundedFloat2 | None
    pred_time_sec: NonNegativeRoundedFloat2 | None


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
) -> ModelEvaluation | RegressionEvaluation:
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
        values = np.asarray(predictions, dtype=float)
        targets = np.asarray(y_true, dtype=float)
        if values.shape != (len(targets),) or not np.isfinite(values).all():
            raise ValueError(
                "Regression predictions must be finite and match input rows."
            )
        if len(targets) < 2:
            raise ValueError("Regression evaluation requires at least two test rows.")
        return RegressionEvaluation(
            mae=float(mean_absolute_error(targets, values)),
            rmse=float(root_mean_squared_error(targets, values)),
            r2=float(r2_score(targets, values, force_finite=False)),
            fit_time_sec=fit_time_sec,
            pred_time_sec=pred_time_sec,
        )
    elif task == "classification":
        if classes is not None and len(classes) > 2:
            if threshold is not None:
                raise ValueError("Multiclass evaluation does not use a threshold.")
            return _evaluate_multiclass_model(
                y_true,
                predictions,
                classes=classes,
                calibration_bins=calibration_bins,
                fit_time_sec=fit_time_sec,
                pred_time_sec=pred_time_sec,
            )
        if threshold is None:
            raise ValueError("Binary evaluation requires a threshold.")
        return _evaluate_binary_model(
            y_true,
            predictions,
            threshold=threshold,
            calibration_bins=calibration_bins,
            fit_time_sec=fit_time_sec,
            pred_time_sec=pred_time_sec,
        )
    else:
        raise ValueError(f"Unknown evaluation task '{task}'.")


def _evaluate_binary_model(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    threshold: float,
    calibration_bins: int = 10,
    fit_time_sec: float | None = None,
    pred_time_sec: float | None = None,
) -> ModelEvaluation:
    """Evaluate a binary classifier from labels and positive probabilities.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted probabilities for the positive class.
        threshold: Probability threshold used to derive predicted classes.
        calibration_bins: Number of equally sized confidence bins used for
            expected calibration error.
        fit_time_sec: Optional time spent fitting the model, in seconds.
        pred_time_sec: Optional time spent generating predictions, in seconds.

    Returns:
        ModelEvaluation containing ROC AUC, PR AUC, classification metrics,
        Brier score, expected calibration error, and the supplied timing values.

    Raises:
        ValueError: If the supplied labels or probabilities are invalid for a
            scikit-learn metric.
    """

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    if calibration_bins < 1:
        raise ValueError("calibration_bins must be a positive integer.")

    y_prob = np.asarray(y_prob, dtype=float)
    if not np.isfinite(y_prob).all() or ((y_prob < 0) | (y_prob > 1)).any():
        raise ValueError("Predicted probabilities must be finite values in [0, 1].")
    y_pred = (y_prob >= threshold).astype(int)
    fraction_positive, mean_predicted = calibration_curve(
        y_true,
        y_prob,
        n_bins=calibration_bins,
        strategy="uniform",
    )
    bin_edges = np.linspace(0.0, 1.0, calibration_bins + 1)
    bin_indices = np.searchsorted(bin_edges[1:-1], y_prob)
    bin_counts = np.bincount(bin_indices, minlength=calibration_bins)
    nonempty_counts = bin_counts[bin_counts > 0]
    calibration_error = float(
        np.average(
            np.abs(fraction_positive - mean_predicted),
            weights=nonempty_counts,
        )
    )

    return ModelEvaluation(
        roc_auc=roc_auc_score(y_true, y_prob),
        pr_auc=average_precision_score(y_true, y_prob),
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        brier_score=brier_score_loss(y_true, y_prob),
        calibration_error=calibration_error,
        fit_time_sec=fit_time_sec,
        pred_time_sec=pred_time_sec,
    )


def _evaluate_multiclass_model(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    classes: tuple[int, ...],
    calibration_bins: int = 10,
    fit_time_sec: float | None = None,
    pred_time_sec: float | None = None,
) -> ModelEvaluation:
    """Evaluate class-aligned multiclass probabilities using macro OVR metrics.

    Args:
        y_true: Ground-truth class labels.
        y_prob: Predicted probabilities for each class.
        classes: Expected class labels.
        calibration_bins: Number of equally sized confidence bins used for
            expected calibration error.
        fit_time_sec: Optional time spent fitting the model, in seconds.
        pred_time_sec: Optional time spent generating predictions, in seconds.
    """
    if calibration_bins < 1:
        raise ValueError("calibration_bins must be a positive integer.")
    probabilities = validate_and_align_probabilities(
        probabilities=y_prob,
        model_classes=classes,
        target_classes=classes,
    )
    labels = np.asarray(y_true)
    if (
        labels.ndim != 1
        or len(labels) != len(probabilities)
        or set(labels) != set(classes)
    ):
        raise ValueError(
            "Evaluation requires every declared class and one label per row."
        )
    indicator = np.column_stack([labels == value for value in classes]).astype(int)
    predicted = np.asarray(classes)[probabilities.argmax(axis=1)]
    errors = []
    for column in range(len(classes)):
        scores = probabilities[:, column]
        bins = np.searchsorted(np.linspace(0, 1, calibration_bins + 1)[1:-1], scores)
        errors.append(
            sum(
                np.mean(bins == i)
                * abs(scores[bins == i].mean() - indicator[bins == i, column].mean())
                for i in range(calibration_bins)
                if (bins == i).any()
            )
        )
    return ModelEvaluation(
        roc_auc=float(
            roc_auc_score(y_true=indicator, y_score=probabilities, average="macro")
        ),
        pr_auc=float(
            average_precision_score(
                y_true=indicator,
                y_score=probabilities,
                average="macro",
            )
        ),
        accuracy=float(accuracy_score(y_true=labels, y_pred=predicted)),
        precision=float(
            precision_score(
                y_true=labels,
                y_pred=predicted,
                labels=list(classes),
                average="macro",
                zero_division=0,
            )
        ),
        recall=float(
            recall_score(
                y_true=labels,
                y_pred=predicted,
                labels=list(classes),
                average="macro",
                zero_division=0,
            )
        ),
        f1=float(
            f1_score(
                y_true=labels,
                y_pred=predicted,
                labels=list(classes),
                average="macro",
                zero_division=0,
            )
        ),
        brier_score=float(
            np.mean(np.sum((probabilities - indicator) ** 2, axis=1)) / 2
        ),
        calibration_error=float(np.mean(errors)),
        fit_time_sec=fit_time_sec,
        pred_time_sec=pred_time_sec,
    )
