"""Metric field types and timing shared across workflows."""

from dataclasses import dataclass
from time import perf_counter
from types import TracebackType
from typing import Annotated, Self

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


@dataclass
class Timer:
    """Measure elapsed time with a monotonic clock."""

    duration: float | None = None

    def __enter__(self) -> Self:
        """Start timing and return this context manager."""
        self._start = perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Store elapsed monotonic time when leaving the context."""
        self.duration = perf_counter() - self._start
