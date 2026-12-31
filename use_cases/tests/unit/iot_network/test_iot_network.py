"""Tests for the UCI RT-IoT2022 multiclass use case."""

import pytest
from _case_support import (
    iot_network_record as _record,
)
from pydantic import ValidationError
from use_cases.iot_network import IotnwInputFeatures


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("proto", None),
        ("service", 42),
        ("id_orig_p", 1.5),
        ("flow_duration", float("inf")),
        ("fwd_iat_avg", float("nan")),
    ],
)
def test_schema_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        IotnwInputFeatures.model_validate(_record() | {field: value})
