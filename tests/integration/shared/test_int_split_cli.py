"""Test the data-splitting command-line integration."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from mlkit import cli

pytestmark = pytest.mark.usefixtures(
    "isolated_cli_environment", "synthetic_use_case_registry"
)


@pytest.mark.smoke
def test_create_split_cli_applies_random_fractions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    import pandas as pd

    pd.DataFrame({"label": [0, 1] * 50}).to_parquet(
        tmp_path / "prepared.parquet", index=False
    )
    monkeypatch.setattr(
        cli, "RuntimeSettings", lambda: SimpleNamespace(data_dir=tmp_path)
    )
    cli.main(
        [
            "create-split",
            "--use_case",
            "random_uc",
            "--input_parquet",
            "prepared.parquet",
            "--test_fraction",
            "0.2",
            "--monitoring_fraction",
            "0.0",
            "--split_name",
            "s",
        ]
    )
    metadata = json.loads((tmp_path / "splits/s.json").read_text())
    assert (
        metadata["fit_rows"],
        metadata["validation_rows"],
        metadata["test_rows"],
        metadata["monitoring_rows"],
    ) == (70, 10, 20, 0)
    assert pd.read_parquet(tmp_path / "splits/s_monitoring.parquet").empty
