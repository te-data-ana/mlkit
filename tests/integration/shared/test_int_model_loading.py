"""Test loading models in integration workflows."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from sklearn.linear_model import LogisticRegression

from mlkit.serving import model_loader
from mlkit.tracking.manifest import (
    LoggedModelReference,
    TrainingManifest,
)
from mlkit.use_cases import UseCase


def test_load_model_loads_logged_mlflow_model_using_manifest(
    binary_use_case: UseCase,
    local_mlflow_uri: str,
    training_manifest_factory: Callable[..., TrainingManifest],
    tmp_path: Path,
) -> None:
    experiment_id = model_loader.mlflow.create_experiment(
        "unregistered-model-test",
        artifact_location=str(tmp_path / "artifacts"),
    )
    model_loader.mlflow.set_experiment(experiment_id=experiment_id)
    estimator = LogisticRegression().fit([[0], [1], [2], [3]], [0, 0, 1, 1])

    with model_loader.mlflow.start_run(experiment_id=experiment_id) as run:
        model_loader.mlflow.set_tag("use_case_name", "binary_uc")
        model_loader.mlflow.set_tag("num_classes", "2")
        model_loader.mlflow.set_tag("task", "classification")
        model_loader.mlflow.set_tag("target_column", binary_use_case.target_column)
        model_loader.mlflow.set_tag(
            "target_values", '{"classes":[0,1],"kind":"classes"}'
        )
        model_loader.mlflow.log_params(
            {"class_selection_strategy": "max_f1", "class_threshold": 0.5}
        )
        model_info = model_loader.mlflow.sklearn.log_model(
            estimator,
            name="model",
        )
        run_id = run.info.run_id

    manifest = training_manifest_factory()
    manifest = replace(
        manifest,
        run=replace(manifest.run, run_id=run_id),
        model=replace(
            manifest.model,
            model_version=None,
            model_reference=LoggedModelReference.from_model_info(model_info),
        ),
    )
    loaded_model = model_loader.load_model(
        use_case=binary_use_case,
        tracking_uri=local_mlflow_uri,
        manifest=manifest,
    )

    assert loaded_model.metadata.model_version is None
    assert loaded_model.metadata.model_reference == manifest.model.model_reference
    assert loaded_model.model.predict_proba([[1]])[0, 1] < 0.5
