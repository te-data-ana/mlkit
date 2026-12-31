"""Tests for garment productivity regression."""

import pandas as pd
import pytest
from _case_support import (
    productivity_record as _record,
)
from pydantic import ValidationError
from use_cases.productivity import (
    PRODUCTIVITY_USE_CASE,
    ProductivityInputFeatures,
)


def test_productivity_schema_retains_fractional_and_missing_values() -> None:
    record = ProductivityInputFeatures.model_validate(_record())
    assert record.no_of_workers == 45.5
    assert record.idle_time == 0.5
    assert record.wip is None
    for field, value in (("team", 1.5), ("wip", -1), ("smv", float("inf"))):
        with pytest.raises(ValidationError):
            ProductivityInputFeatures.model_validate(_record() | {field: value})
    frame = pd.DataFrame([_record() | {"actual_productivity": 1.12}])
    assert PRODUCTIVITY_USE_CASE.validate(frame).loc[0, "actual_productivity"] == 1.12
