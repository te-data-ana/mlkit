"""Pytest policies shared by both test roots."""

import os

import pytest

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
# A Tk figure garbage-collected off the main thread aborts the interpreter (SIGILL).
# Set before Matplotlib is imported; subprocesses started by tests inherit it.
os.environ["MPLBACKEND"] = "Agg"

TEST_LEVELS = ("unit", "integration", "e2e")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Require exactly one test level before marker-based deselection."""
    invalid = []
    for item in items:
        levels = [level for level in TEST_LEVELS if item.get_closest_marker(level)]
        if len(levels) != 1:
            found = ", ".join(levels) if levels else "no level marker"
            invalid.append(f"  {item.nodeid}: {found}")
    if invalid:
        raise pytest.UsageError(
            "Tests must have exactly one level marker (unit, integration, or e2e):\n"
            + "\n".join(invalid)
        )
