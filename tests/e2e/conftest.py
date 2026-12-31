"""Function-scoped environment for offline workflow tests."""

from pathlib import Path

import pytest

from mlkit.config.settings import RuntimeSettings
from mlkit.use_cases import registry


def pytest_itemcollected(item: pytest.Item) -> None:
    """Mark collected core end-to-end tests."""
    item.add_marker(pytest.mark.e2e)


@pytest.fixture
def workflow_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_mlflow_uri: str,
    isolated_cli_environment: None,
) -> RuntimeSettings:
    """Provide temporary storage and empty, explicitly registered use cases."""
    settings = RuntimeSettings(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        artifact_dir=tmp_path / "artifacts",
        tracking_dir=tmp_path / "tracking",
        logging_dir=tmp_path / "logs",
        mlflow_tracking_uri=local_mlflow_uri,
    )
    for name, value in {
        "MLKIT_PROJECT_ROOT": settings.project_root,
        "DATA_DIR": settings.data_dir,
        "ARTIFACT_DIR": settings.artifact_dir,
        "TRACKING_DIR": settings.tracking_dir,
        "LOGGING_DIR": settings.logging_dir,
    }.items():
        monkeypatch.setenv(name, str(value))
    for name in ("MODEL_MANIFEST", "MODEL_NAME", "MODEL_ALIAS", "MODEL_VERSION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("API_PORT", "8000")
    monkeypatch.setenv("LOG_FEATURES", "false")
    monkeypatch.setattr(registry, "USE_CASES", {})
    monkeypatch.setattr(registry, "_DISCOVERED", True)
    monkeypatch.setattr(registry, "_FORECAST_CASES", {})
    monkeypatch.setattr(registry, "_FORECAST_DISCOVERED", True)
    settings.data_dir.mkdir()
    return settings
