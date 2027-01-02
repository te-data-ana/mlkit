"""Test multiclass registry inference and manifest behavior end to end."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient

from mlkit.config import RuntimeSettings
from mlkit.data.splitting import create_data_splits
from mlkit.serving.model_loader import LoadedModel, ModelMetadata, load_model
from mlkit.serving.predictor import Predictor
from mlkit.tracking import TrainingManifest
from mlkit.training import jobs
from mlkit.use_cases import UseCase

pytestmark = pytest.mark.usefixtures("synthetic_use_case_registry")


def test_multiclass_registered_model_and_manifest_use_argmax(
    tmp_path: Path,
    local_mlflow_uri: str,
    sample_config_yaml: Path,
    multiclass_use_case: UseCase,
    multiclass_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    tracking_uri = local_mlflow_uri
    settings = RuntimeSettings(
        data_dir=tmp_path,
        artifact_dir=tmp_path / "artifacts",
        mlflow_tracking_uri=tracking_uri,
    )
    raw = yaml.safe_load(sample_config_yaml.read_text())
    raw["use_case"] = multiclass_use_case.name
    raw["split"]["name"] = "s"
    raw["model"] = {"model_alias": "dt", "model_params": {}}
    raw["calibration"]["method"] = "none"
    raw["training"] = {"n_jobs": 1}
    sample_config_yaml.write_text(yaml.safe_dump(raw))
    create_data_splits(
        multiclass_use_case,
        multiclass_data_factory(300),
        split_name="s",
        settings=settings,
    )
    result = jobs.run_training_job(
        config_file=sample_config_yaml, register_model=True, settings=settings
    )
    manifest = TrainingManifest.read(tmp_path / "manifests/multi_uc-dt-s.json")
    assert manifest.training.class_selection_strategy == "argmax"
    assert manifest.training.threshold is None
    params = (
        MlflowClient(tracking_uri=tracking_uri).get_run(manifest.run.run_id).data.params
    )
    assert params["class_selection_strategy"] == "argmax"
    assert "threshold_strategy" not in params
    assert "class_threshold" not in params

    reference = pd.read_parquet(tmp_path / "splits/s_test.parquet")
    manifest_model = load_model(
        use_case=multiclass_use_case, tracking_uri=tracking_uri, manifest=manifest
    )
    registry_model = load_model(
        use_case=multiclass_use_case,
        tracking_uri=tracking_uri,
        model_name="multi_uc-model",
        model_version=manifest.model.model_version,
    )
    expected = Predictor(
        LoadedModel(
            result.trained_pipeline,
            ModelMetadata("multi_uc-model", None, manifest.model.model_version, None),
            multiclass_use_case,
        )
    ).predict_batch(reference)
    for loaded in (manifest_model, registry_model):
        actual = Predictor(loaded).predict_batch(reference)
        pd.testing.assert_series_equal(
            actual["predicted_value"], expected["predicted_value"]
        )
