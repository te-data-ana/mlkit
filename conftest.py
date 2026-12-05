"""Pytest policies shared by both test roots."""

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Require an isolation marker before marker-based deselection."""
    unmarked = [
        item.nodeid
        for item in items
        if not (
            item.get_closest_marker("unit") or item.get_closest_marker("integration")
        )
    ]
    if unmarked:
        raise pytest.UsageError(
            "Tests must have a unit or integration marker:\n"
            + "\n".join(f"  {nodeid}" for nodeid in unmarked)
        )
