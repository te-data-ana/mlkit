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
        """Store elapsed monotonic time when leaving the context.

        Args:
            exc_type: Type of an exception raised inside the context, if any.
            exc_value: Exception raised inside the context, if any.
            traceback: Traceback for the exception, if any.
        """
        self.duration = perf_counter() - self._start
