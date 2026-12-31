"""Tests for the wine quality regression use case."""

import numpy as np
import pandas as pd
import pytest
from _case_support import (
    winequal_record as _record,
)
from pydantic import ValidationError
from scipy.special import logit
from use_cases.winequal import WINEQUAL_USE_CASE, WinequalInputFeatures
from use_cases.winequal.target_transform import forward, inverse

from mlkit.use_cases import get_use_case

pytestmark = pytest.mark.usecase


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("color", "rose"),
        ("alcohol", -1),
        ("p_h", float("nan")),
        ("density", float("inf")),
        ("free_sulfur_dioxide", None),
    ],
)
def test_invalid_features(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        WinequalInputFeatures.model_validate(_record() | {field: value})


@pytest.mark.unit
def test_contract_and_target_validation() -> None:
    assert get_use_case("winequal") is WINEQUAL_USE_CASE
    assert WINEQUAL_USE_CASE.split_strategy == "random"
    assert WINEQUAL_USE_CASE.categorical_columns == ("color",)
    rows = pd.DataFrame(
        [_record() | {"quality": 0}, _record() | {"color": "white", "quality": 10}]
    )
    result = WINEQUAL_USE_CASE.validate(rows)
    assert result["free_sulfur_dioxide"].tolist() == [11.5, 11.5]
    assert result["quality"].tolist() == [0, 10]
    for value in (-1, 10.1, 3.5, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            WINEQUAL_USE_CASE.validate(pd.DataFrame([_record() | {"quality": value}]))
    missing = _record()
    del missing["color"]
    with pytest.raises(ValidationError):
        WinequalInputFeatures.model_validate(missing)


@pytest.mark.unit
def test_target_transform_roundtrip_and_bounds() -> None:
    scores = np.arange(11, dtype=float).reshape(-1, 1)
    np.testing.assert_array_equal(inverse(forward(scores)), scores)
    values = np.array([[-1000.0], [1000.0], [logit(0.45)], [logit(0.55)]])
    np.testing.assert_array_equal(inverse(values).ravel(), [0, 10, 4, 6])
    for invalid in ([[11.0]], [[-1.0]], [[float("nan")]], [1.0], [[1.0, 2.0]]):
        with pytest.raises(ValueError):
            forward(invalid)
    for invalid in ([[float("inf")]], [1.0], [[1.0, 2.0]]):
        with pytest.raises(ValueError):
            inverse(invalid)
