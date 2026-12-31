"""Tests for the UCI bicycle rental regression use case."""

import pandas as pd
import pytest
from _case_support import (
    bikerent_record as _record,
)
from pydantic import ValidationError
from use_cases.bikerent import (
    BIKERENT_USE_CASE,
    BikerentInputFeatures,
)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("season", 5),
        ("mnth", 0),
        ("mnth", 1.5),
        ("hr", 24),
        ("holiday", 2),
        ("weekday", -1),
        ("workingday", -1),
        ("weathersit", 0),
        ("temp", -0.01),
        ("atemp", 1.01),
        ("hum", float("nan")),
        ("windspeed", float("inf")),
    ],
)
def test_invalid_features(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        BikerentInputFeatures.model_validate(_record() | {field: value})


def test_schema_and_target_boundaries() -> None:
    BikerentInputFeatures.model_validate(_record() | {"hr": 0, "temp": 1.0})
    missing = _record()
    del missing["hr"]
    with pytest.raises(ValidationError):
        BikerentInputFeatures.model_validate(missing)
    validated = BIKERENT_USE_CASE.validate(pd.DataFrame([_record() | {"cnt": 0}]))
    assert validated.loc[0, "cnt"] == 0
    for target in (-1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            BIKERENT_USE_CASE.validate(pd.DataFrame([_record() | {"cnt": target}]))
