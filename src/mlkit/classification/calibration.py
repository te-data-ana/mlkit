"""Fit and visualize classification probability calibration."""

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd
from joblib import parallel_backend
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV, calibration_curve


def fit_calibrated_classifier(
    estimator: BaseEstimator,
    features: pd.DataFrame,
    targets: pd.Series,
    *,
    method: str,
    cv: list[tuple[np.ndarray, np.ndarray]],
    n_jobs: int,
    fit_params: Mapping[str, pd.DataFrame],
) -> CalibratedClassifierCV:
    """Fit a calibrated classifier without regenerating the supplied folds.

    Args:
        estimator: Unfitted classifier.
        features: Training feature values.
        targets: Training labels.
        method: Validated probability calibration method.
        cv: Fit and calibration indices for each fold.
        n_jobs: Job budget for fitting folds.
        fit_params: Optional estimator fit arguments, such as split metadata.

    Returns:
        The fitted ensemble of fold classifiers and calibrators.
    """
    calibrated = CalibratedClassifierCV(
        estimator=estimator, method=method, cv=cv, ensemble=True, n_jobs=n_jobs
    )
    with parallel_backend("loky", inner_max_num_threads=1):
        return calibrated.fit(features, targets, **fit_params)


def reliability_diagram(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int,
    classes: tuple[int, ...] | None = None,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> Figure:
    """Build a reliability diagram with sample counts for each plotted bin.

    Args:
        y_true: Ground-truth labels.
        y_prob: Positive-class probabilities, or a matrix with one column per
            class when ``classes`` is supplied.
        n_bins: Number of probability bins.
        classes: Class labels in the order of the probability matrix columns.
            Each class is plotted against all other classes.
        strategy: Equal-width ``"uniform"`` bins or approximately equal-count
            ``"quantile"`` bins. This does not change the separately computed
            expected calibration error.

    Returns:
        A Matplotlib figure suitable for logging as an MLflow artifact.
    """
    if classes is None:
        curves = [("Model", y_true, y_prob)]
    else:
        labels, probabilities = np.asarray(y_true), np.asarray(y_prob)
        curves = [
            (str(value), labels == value, probabilities[:, index])
            for index, value in enumerate(classes)
        ]

    binned_curves = []
    for label, actual, probability in curves:
        fraction_positive, mean_predicted = calibration_curve(
            y_true=actual, y_prob=probability, n_bins=n_bins, strategy=strategy
        )
        probabilities = np.asarray(probability).reshape(-1)
        if strategy == "uniform":
            edges = np.linspace(0.0, 1.0, n_bins + 1)
        else:
            edges = np.percentile(probabilities, np.linspace(0, 1, n_bins + 1) * 100)
        bin_indices = np.searchsorted(edges[1:-1], probabilities)
        counts = np.bincount(bin_indices, minlength=n_bins)
        binned_curves.append(
            (label, fraction_positive, mean_predicted, counts[counts > 0])
        )

    figure = Figure(figsize=(7, 5 + 1.1 * max(1, len(curves))))
    grid = figure.add_gridspec(
        1 + max(1, len(curves)), 1, height_ratios=[4] + [1] * max(1, len(curves))
    )
    axes = figure.add_subplot(grid[0])
    count_axes = [
        figure.add_subplot(grid[index + 1], sharex=axes)
        for index in range(max(1, len(curves)))
    ]
    axes.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    max_count = max((int(counts.max()) for _, _, _, counts in binned_curves), default=1)
    for (label, fraction_positive, mean_predicted, counts), count_ax in zip(
        binned_curves, count_axes, strict=False
    ):
        (line,) = axes.plot(mean_predicted, fraction_positive, label=label)
        color = line.get_color()
        axes.scatter(
            mean_predicted,
            fraction_positive,
            s=200 * counts / max_count,
            color=color,
            zorder=3,
        )
        count_ax.vlines(mean_predicted, 0, counts, color=color, linewidth=2)
        count_ax.set_ylabel("Count" if classes is None else f"Count\n{label}")
        count_ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        count_ax.set_ylim(bottom=0)
        count_ax.grid(True, alpha=0.3)

    axes.set(
        ylabel="Fraction of positives",
        title="Reliability Diagram",
        xlim=(-0.025, 1.025),
        ylim=(-0.025, 1.025),
    )
    count_axes[-1].set_xlabel("Mean predicted probability")
    axes.tick_params(labelbottom=False)
    for count_ax in count_axes[:-1]:
        count_ax.tick_params(labelbottom=False)
    axes.grid(True, alpha=0.3)
    curve_legend = axes.legend(loc="upper left")
    axes.add_artist(curve_legend)
    if binned_curves:
        reference_counts = sorted({1, (max_count + 1) // 2, max_count})
        handles = [
            axes.scatter([], [], s=200 * count / max_count, color="gray")
            for count in reference_counts
        ]
        axes.legend(
            handles,
            [str(count) for count in reference_counts],
            title="Samples/bin",
            loc="lower right",
        )
    figure.tight_layout()
    return figure
