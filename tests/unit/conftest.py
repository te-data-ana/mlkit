"""Markers for core unit tests."""

import pytest


def pytest_itemcollected(item: pytest.Item) -> None:
    """Mark collected core unit tests."""
    item.add_marker(pytest.mark.unit)
