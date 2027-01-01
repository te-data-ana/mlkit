"""Timing utilities shared across MLkit workflows."""

from dataclasses import dataclass
from time import perf_counter
from types import TracebackType
from typing import Self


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
