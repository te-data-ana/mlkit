"""Shared experiment configuration fixtures for use-case integration tests."""

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def experiment_config(tmp_path: Path) -> Callable[[str], Path]:
    """Create an isolated experiment based on a use-case pipeline."""

    def create(use_case: str) -> Path:
        source = (
            Path(__file__).resolve().parents[2] / "pipeline" / use_case / "params.yaml"
        )
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        raw["split"]["name"] = "s"
        raw["registration"]["enabled"] = False
        raw["calibration"]["method"] = "none"
        raw["training"]["n_jobs"] = 1
        path = tmp_path / "experiment.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return path

    return create
