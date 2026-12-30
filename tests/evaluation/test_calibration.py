from typing import Literal, cast

import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve

from mlkit.classification.calibration import reliability_diagram


@pytest.mark.unit
@pytest.mark.parametrize(
    ("strategy", "labels", "probabilities", "expected_counts"),
    [
        ("uniform", [0, 0, 1, 1, 1], [0.0, 0.25, 0.25, 0.75, 1.0], [3, 1, 1]),
        ("quantile", [0, 0, 1, 0, 1, 1], [0.0, 0.1, 0.1, 0.1, 0.8, 1.0], [4, 2]),
    ],
)
def test_reliability_diagram_counts_match_curve_bins(
    strategy: Literal["uniform", "quantile"],
    labels: list[int],
    probabilities: list[float],
    expected_counts: list[int],
) -> None:
    figure = reliability_diagram(
        y_true=labels, y_prob=probabilities, n_bins=4, strategy=strategy
    )

    assert isinstance(figure, Figure)
    assert len(figure.axes) == 2
    axes, count_axes = figure.axes
    expected_fraction, expected_mean = calibration_curve(
        labels, probabilities, n_bins=4, strategy=strategy
    )
    np.testing.assert_allclose(axes.lines[1].get_xdata(), expected_mean)
    np.testing.assert_allclose(axes.lines[1].get_ydata(), expected_fraction)
    np.testing.assert_allclose(
        axes.collections[0].get_offsets(),
        np.column_stack((expected_mean, expected_fraction)),
    )
    sizes = axes.collections[0].get_sizes()
    np.testing.assert_allclose(
        sizes / sizes.max(), np.array(expected_counts) / max(expected_counts)
    )
    segments = count_axes.collections[0].get_segments()
    np.testing.assert_allclose([segment[1, 0] for segment in segments], expected_mean)
    np.testing.assert_allclose([segment[1, 1] for segment in segments], expected_counts)
    assert sum(expected_counts) == len(labels)


@pytest.mark.unit
def test_reliability_diagram_defaults_to_uniform() -> None:
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.3, 0.9]
    figure = reliability_diagram(labels, probabilities, n_bins=3)
    fraction, mean = calibration_curve(
        labels, probabilities, n_bins=3, strategy="uniform"
    )
    np.testing.assert_allclose(figure.axes[0].lines[1].get_xdata(), mean)
    np.testing.assert_allclose(figure.axes[0].lines[1].get_ydata(), fraction)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("strategy", "class_counts"),
    [
        ("uniform", ([2, 2], [4], [3, 1])),
        ("quantile", ([2, 2], [3, 1], [2, 2])),
    ],
)
def test_reliability_diagram_multiclass_counts_match_class_curves(
    strategy: Literal["uniform", "quantile"], class_counts: tuple[list[int], ...]
) -> None:
    labels = [0, 0, 1, 2]
    probabilities = np.array(
        [[0.8, 0.2, 0.0], [0.6, 0.1, 0.3], [0.2, 0.3, 0.5], [0.1, 0.2, 0.7]]
    )
    figure = reliability_diagram(
        labels, probabilities, n_bins=2, classes=(0, 1, 2), strategy=strategy
    )
    assert len(figure.axes) == 4
    axes = figure.axes[0]
    for index, expected_counts in enumerate(class_counts):
        count_axes = figure.axes[index + 1]
        fraction, mean = calibration_curve(
            np.asarray(labels) == index,
            probabilities[:, index],
            n_bins=2,
            strategy=strategy,
        )
        np.testing.assert_allclose(axes.lines[index + 1].get_xdata(), mean)
        np.testing.assert_allclose(axes.lines[index + 1].get_ydata(), fraction)
        segments = count_axes.collections[0].get_segments()
        np.testing.assert_allclose([segment[1, 0] for segment in segments], mean)
        np.testing.assert_allclose(
            [segment[1, 1] for segment in segments], expected_counts
        )
        np.testing.assert_allclose(
            count_axes.collections[0].get_colors()[0],
            axes.collections[index].get_facecolors()[0],
        )
        assert sum(expected_counts) == len(labels)


@pytest.mark.unit
def test_reliability_diagram_rejects_invalid_strategy() -> None:
    strategy = cast(Literal["uniform", "quantile"], "invalid")
    with pytest.raises(ValueError, match="strategy"):
        reliability_diagram([0, 1], [0.2, 0.8], n_bins=2, strategy=strategy)
