"""Markers for bundled use-case integration tests."""

import pytest


def pytest_itemcollected(item: pytest.Item) -> None:
    """Mark collected bundled use-case integration tests."""
    item.add_marker(pytest.mark.integration)
    item.add_marker(pytest.mark.usecase)
