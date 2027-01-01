"""Isolated resources shared by integration tests."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from mlkit.config.settings import RuntimeSettings
from mlkit.use_cases import UseCase

if TYPE_CHECKING:
    from mlkit.training import TrainingResult


@contextmanager
def isolated_mlflow(tmp_path: Path) -> Iterator[str]:
    """Select a temporary SQLite store and restore MLflow state at exit."""
    import mlflow
    from mlflow.tracking import fluent
    from mlflow.tracking._model_registry import utils as registry_utils
    from mlflow.tracking._tracking_service import utils as tracking_utils

    if mlflow.active_run() is not None:
        pytest.fail("Cannot start an isolated MLflow store with an active run.")
    end_run = mlflow.end_run
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    with pytest.MonkeyPatch.context() as state:
        # Restoring only the environment leaves MLflow's cached values behind.
        state.setattr(tracking_utils, "_tracking_uri", None)
        state.setattr(registry_utils, "_registry_uri", None)
        state.setattr(fluent, "_active_experiment_id", None)
        state.setenv("MLFLOW_TRACKING_URI", uri)
        state.setenv("MLFLOW_REGISTRY_URI", uri)
        for name in ("MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_RUN_ID"):
            state.setenv(name, "")
            state.delenv(name)
        try:
            yield uri
        finally:
            if mlflow.active_run() is not None:
                while mlflow.active_run() is not None:
                    end_run(status="KILLED")
                pytest.fail("Test left an active MLflow run.")


@pytest.fixture
def local_mlflow_uri(tmp_path: Path) -> Iterator[str]:
    """Provide an isolated tracking and registry URI for one test."""
    with isolated_mlflow(tmp_path) as uri:
        yield uri


@dataclass(frozen=True)
class RegisteredModel:
    """Training result and local registry selector used by tests."""

    result: "TrainingResult"
    tracking_uri: str
    model_name: str
    model_alias: str


@pytest.fixture
def registered_model(
    tmp_path: Path,
    generated_training_df: pd.DataFrame,
    local_mlflow_uri: str,
    sample_config_yaml: Path,
    binary_use_case: UseCase,
    synthetic_use_case_registry: None,
) -> RegisteredModel:
    """Train and promote a model using real cohorts and a local registry."""
    from mlkit.data import splitting, storage
    from mlkit.training import jobs as train

    settings = RuntimeSettings(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        artifact_dir=tmp_path / "artifacts",
        mlflow_tracking_uri=local_mlflow_uri,
    )
    df = pd.concat([generated_training_df] * 10, ignore_index=True)
    df.columns = splitting.normalize_strings(df.columns)
    df["reference_date"] = pd.date_range("2026-01-01", periods=len(df))
    storage.write_parquet_dataset(
        df=df,
        dataset_name="integration",
        timestamp_column="reference_date",
        settings=settings,
    )
    splitting.create_data_splits(
        use_case=binary_use_case,
        df=df,
        split_name="integration",
        settings=settings,
    )
    result = train.run_training_job(
        config_file=sample_config_yaml,
        register_model=True,
        promote_model=True,
        settings=settings,
    )
    return RegisteredModel(
        result=result,
        tracking_uri=local_mlflow_uri,
        model_name=f"{binary_use_case.name}-model",
        model_alias="champion",
    )
