"""Validated numeric types shared by task-specific evaluation metrics."""

from typing import Annotated

from pydantic import AfterValidator, Field

NonNegativeRoundedFloat = Annotated[
    float,
    Field(
        strict=True,
        ge=0,
        allow_inf_nan=False,
    ),
    AfterValidator(lambda v: round(v, 5)),
]


NonNegativeRoundedFloat2 = Annotated[
    float,
    Field(
        strict=True,
        ge=0,
        allow_inf_nan=False,
    ),
    AfterValidator(lambda v: round(v, 2)),
]


RoundedFloat = Annotated[
    float,
    Field(
        strict=True,
        allow_inf_nan=False,
    ),
    AfterValidator(lambda v: round(v, 5)),
]
