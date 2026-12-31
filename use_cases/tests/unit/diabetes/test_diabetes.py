"""Tests for the CDC diabetes use case."""

import pytest
from _case_support import (
    diabetes_record as _record,
)
from pydantic import ValidationError
from use_cases.diabetes import (
    DiabetesInputFeatures,
)


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "valid", "invalid"),
    [
        ("high_bp", 1, 2),
        ("sex", 0, -1),
        ("bmi", 0, -1),
        ("ment_hlth", 0, -1),
        ("phys_hlth", 30, 31),
        ("gen_hlth", 5, 6),
        ("age", 13, 14),
        ("education", 6, 0),
        ("income", 8, 9),
        ("age", 1, 1.5),
    ],
)
def test_schema_bounds(field: str, valid: int, invalid: float) -> None:
    record = _record()
    assert getattr(DiabetesInputFeatures(**(record | {field: valid})), field) == valid
    with pytest.raises(ValidationError):
        DiabetesInputFeatures(**(record | {field: invalid}))


@pytest.mark.usecase
@pytest.mark.unit
def test_schema_rejects_missing_and_nonfinite_values() -> None:
    record = _record()
    del record["income"]
    with pytest.raises(ValidationError):
        DiabetesInputFeatures(**record)
    with pytest.raises(ValidationError):
        DiabetesInputFeatures(**(_record() | {"bmi": float("nan")}))
