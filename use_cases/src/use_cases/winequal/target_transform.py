"""Scaled-logit target transformation for integer wine quality scores."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, logit


def _values(values: ArrayLike) -> NDArray[np.float64]:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 1 or not np.isfinite(result).all():
        raise ValueError("Wine quality values must be finite single-column arrays.")
    return result


def forward(values: ArrayLike) -> NDArray[np.float64]:
    """Scale bounded scores to the unit interval and apply the logit.

    Args:
        values: Two-dimensional array of quality scores.

    Returns:
        Transformed scores with the original shape.

    Raises:
        ValueError: If scores are nonfinite, malformed, or outside 0-10.
    """
    scores = _values(values)
    if ((scores < 0) | (scores > 10)).any():
        raise ValueError("Wine quality scores must be between 0 and 10.")
    return logit(np.clip(scores / 10, 1e-6, 1 - 1e-6))


def inverse(values: ArrayLike) -> NDArray[np.float64]:
    """Invert the logit and round scores to the nearest integer, ties to even.

    Args:
        values: Two-dimensional array of finite transformed predictions.

    Returns:
        Integer-valued floating-point predictions between 0 and 10.

    Raises:
        ValueError: If predictions are nonfinite or malformed.
    """
    return np.rint(expit(_values(values)) * 10)
