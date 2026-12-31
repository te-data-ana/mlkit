"""Markers for core integration tests."""

import pytest


def pytest_itemcollected(item: pytest.Item) -> None:
    """Mark collected core integration tests."""
    item.add_marker(pytest.mark.integration)
