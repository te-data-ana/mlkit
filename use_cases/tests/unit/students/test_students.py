"""Tests for the UCI students multiclass use case."""

import pandas as pd
import pytest
from _case_support import (
    students_frame as _frame,
)
from _case_support import (
    students_record as _record,
)
from pydantic import ValidationError
from use_cases.students import StudentsInputFeatures
from use_cases.students.features import CATEGORICAL_COLUMNS, StudentsFeatureBuilder


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("course", 42),
        ("gender", 2),
        ("age_at_enrollment", -1),
        ("curricular_units_1st_sem_grade", 20.1),
        ("admission_grade", float("inf")),
        ("inflation_rate", float("nan")),
        ("nacionality", None),
    ],
)
def test_schema_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        StudentsInputFeatures.model_validate(_record() | {field: value})


@pytest.mark.usecase
@pytest.mark.unit
def test_builder_marks_categories_without_mutating_input() -> None:
    source = _frame(6).drop(columns="target")
    original = source.copy()
    result = StudentsFeatureBuilder().fit_transform(source)
    pd.testing.assert_frame_equal(source, original)
    assert all(
        isinstance(result[name].dtype, pd.CategoricalDtype)
        for name in CATEGORICAL_COLUMNS
    )
    assert pd.api.types.is_numeric_dtype(result["curricular_units_1st_sem_grade"])
