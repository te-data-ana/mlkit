"""Test classification probability handling."""

import pytest

from mlkit.classification.probabilities import validate_and_align_probabilities


@pytest.mark.parametrize(
    "probabilities",
    [
        [[0.5, 0.5]],
        [[0.5, 0.5, 0.5]],
        [[-0.1, 0.5, 0.6]],
        [[float("nan"), 0.5, 0.5]],
    ],
)
def test_aligned_probabilities_are_still_validated(
    probabilities: list[list[float]],
) -> None:
    with pytest.raises(ValueError):
        validate_and_align_probabilities(probabilities, (0, 1, 2), (0, 1, 2))
