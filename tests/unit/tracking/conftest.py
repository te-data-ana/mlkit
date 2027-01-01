"""Fixtures shared by tracking tests."""

from unittest.mock import Mock

import pytest

from mlkit.tracking.registry import ModelRegistry


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> ModelRegistry:
    monkeypatch.setattr("mlkit.tracking.registry.MlflowClient", Mock())
    return ModelRegistry()
