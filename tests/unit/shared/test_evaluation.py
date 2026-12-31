import subprocess
import sys

import pytest

from mlkit import _evaluation


@pytest.mark.unit
def test_task_metrics_are_usable_without_loading_tabular_workflows() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import mlkit.classification.metrics\n"
                "import mlkit.regression.metrics\n"
                "assert 'mlkit.training' not in sys.modules\n"
                "assert 'mlkit.serving' not in sys.modules\n"
            ),
        ],
        check=True,
    )


@pytest.mark.unit
def test_timer_records_elapsed_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    # Freeze the clock so the context manager's measured duration is deterministic.
    clock = iter([10.0, 10.25])
    monkeypatch.setattr(_evaluation, "perf_counter", lambda: next(clock))

    with _evaluation.Timer() as timer:
        pass

    assert timer.duration == pytest.approx(0.25)
