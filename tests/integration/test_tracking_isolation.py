"""Verify isolation of the local tracking fixture."""

import os
from pathlib import Path

import mlflow
import pytest

from tests.integration import isolated_mlflow


@pytest.mark.integration
def test_isolated_mlflow_restores_previous_store_and_experiment(tmp_path: Path) -> None:
    outer, inner = tmp_path / "outer", tmp_path / "inner"
    outer.mkdir()
    inner.mkdir()

    with isolated_mlflow(outer) as outer_uri:
        mlflow.set_tracking_uri(outer_uri)
        registry_uri = f"sqlite:///{outer / 'registry.db'}"
        mlflow.set_registry_uri(registry_uri)
        original = mlflow.set_experiment("outer")

        with isolated_mlflow(inner) as inner_uri:
            assert mlflow.get_tracking_uri() == mlflow.get_registry_uri() == inner_uri
            assert "MLFLOW_EXPERIMENT_ID" not in os.environ
            mlflow.set_tracking_uri(inner_uri)
            mlflow.set_registry_uri(inner_uri)
            mlflow.set_experiment("first-inner")
            experiment = mlflow.set_experiment("second-inner")
            assert experiment.experiment_id != original.experiment_id
            os.environ["MLFLOW_EXPERIMENT_NAME"] = "second-inner"

        assert mlflow.get_tracking_uri() == outer_uri
        assert mlflow.get_registry_uri() == registry_uri
        assert "MLFLOW_EXPERIMENT_NAME" not in os.environ
        with mlflow.start_run() as run:
            assert run.info.experiment_id == original.experiment_id
