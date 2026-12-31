"""Markers for bundled use-case unit tests."""

import pytest


def pytest_itemcollected(item: pytest.Item) -> None:
    """Mark collected bundled use-case unit tests."""
    item.add_marker(pytest.mark.unit)
    item.add_marker(pytest.mark.usecase)
