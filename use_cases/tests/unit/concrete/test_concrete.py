"""Tests for the concrete regression contract."""

import pandas as pd
import pytest
from _case_support import (
    concrete_record as _record,
)
from pydantic import ValidationError
from use_cases.concrete import CONCRETE_USE_CASE, ConcreteInputFeatures


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("blast_furnace_slag", -1.0),
        ("water", float("nan")),
        ("cement", float("inf")),
        ("age", 0),
        ("age", 1.5),
    ],
)
def test_concrete_invalid_features(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        ConcreteInputFeatures.model_validate(_record() | {field: value})


@pytest.mark.usecase
@pytest.mark.unit
def test_concrete_fractional_slag_and_continuous_target() -> None:
    df = pd.DataFrame([_record() | {"concrete_compressive_strength": 33.25}])
    result = CONCRETE_USE_CASE.validate(df)
    assert result.loc[0, "blast_furnace_slag"] == 142.5
    assert result.loc[0, "concrete_compressive_strength"] == 33.25
    missing = _record()
    del missing["cement"]
    with pytest.raises(ValidationError):
        ConcreteInputFeatures.model_validate(missing)
    for target in (-1, 0, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            CONCRETE_USE_CASE.validate(
                pd.DataFrame([_record() | {"concrete_compressive_strength": target}])
            )
