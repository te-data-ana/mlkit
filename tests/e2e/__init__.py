"""Helpers for running complete workflows through the CLI."""

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from mlkit import cli
from mlkit.config.settings import RuntimeSettings
from mlkit.use_cases import UseCase, register_use_case


def train_tabular_workflow(
    settings: RuntimeSettings,
    use_case: UseCase,
    rows: pd.DataFrame,
    *,
    model_alias: str,
    model_params: dict[str, Any],
    register_model: bool,
) -> Path:
    """Split synthetic input and train from YAML, returning the manifest path."""
    register_use_case(use_case)
    rows.to_parquet(settings.data_dir / "input.parquet", index=False)
    cli.main(
        [
            "create-split",
            "--use_case",
            use_case.name,
            "--input_parquet",
            "input.parquet",
            "--split_name",
            "e2e",
            "--random_state",
            "42",
            "--validation_fraction",
            "0.25",
            "--test_fraction",
            "0.25",
            "--monitoring_fraction",
            "0",
        ]
    )
    config = settings.project_root / "training.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": use_case.name,
                "split": {"name": "e2e"},
                "random_state": 42,
                "model": {"model_alias": model_alias, "model_params": model_params},
                "training": {"n_jobs": 1},
                "registration": {"enabled": register_model},
            }
        ),
        encoding="utf-8",
    )
    cli.main(["train", "--config", str(config)])
    return settings.data_dir / "manifests" / f"{use_case.name}-{model_alias}-e2e.json"
