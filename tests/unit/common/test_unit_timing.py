"""Test common timing utilities."""

import pytest

from mlkit.common import timing
from mlkit.common.timing import Timer


def test_timer_records_elapsed_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    # Freeze the clock so the context manager's measured duration is deterministic.
    clock = iter([10.0, 10.25])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(clock))

    with Timer() as timer:
        pass

    assert timer.duration == pytest.approx(0.25)
