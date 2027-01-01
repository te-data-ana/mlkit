"""Fixtures and helpers for data-splitting tests."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from mlkit.data import splitting, storage

SPLITTING_NAMES = ("fit", "validation", "test", "monitoring")


@pytest.fixture
def splitting_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect split storage to a temporary directory."""
    settings = SimpleNamespace(data_dir=tmp_path)
    monkeypatch.setattr(storage, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(splitting, "RuntimeSettings", lambda: settings)
    return tmp_path


def splitting_parts(splitting_data_dir: Path, name: str = "s") -> list[pd.DataFrame]:
    """Read all persisted parts for one named split."""
    return [
        pd.read_parquet(splitting_data_dir / "splits" / f"{name}_{part}.parquet")
        for part in SPLITTING_NAMES
    ]
