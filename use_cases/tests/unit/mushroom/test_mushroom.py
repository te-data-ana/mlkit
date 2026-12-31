"""Tests for the Secondary Mushroom use case."""

import pytest
from _case_support import (
    mushroom_record as _record,
)
from pydantic import ValidationError
from use_cases.mushroom import (
    MushroomInputFeatures,
)


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cap_shape", None),
        ("cap_shape", "invalid"),
        ("cap_surface", "__missing__"),
        ("stem_height", -1),
        ("stem_width", float("inf")),
        ("cap_diameter", float("nan")),
    ],
)
def test_schema_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        MushroomInputFeatures(**(_record() | {field: value}))
