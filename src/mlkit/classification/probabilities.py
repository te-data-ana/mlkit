"""Class order and probability validation for classification."""

import numpy as np
from numpy.typing import ArrayLike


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
