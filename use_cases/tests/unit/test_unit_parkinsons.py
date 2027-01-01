"""Tests for Parkinson's telemonitoring."""

import pytest
from _case_support import (
    parkinsons_record as _record,
)
from pydantic import ValidationError
from use_cases.parkinsons import ParkinsonsInputFeatures


def test_parkinsons_schema_validates_demographics_and_finite_values() -> None:
    ParkinsonsInputFeatures.model_validate(_record())
    for field, value in (("sex", 2), ("age", -1), ("jitter_pct", float("nan"))):
        with pytest.raises(ValidationError):
            ParkinsonsInputFeatures.model_validate(_record() | {field: value})
