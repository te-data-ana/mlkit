import json
from dataclasses import replace
from pathlib import Path

import pytest

from mlkit.tracking.manifest import TrainingManifest


@pytest.mark.unit
@pytest.mark.parametrize("registered", [True, False])
def test_manifest_round_trip(
    tmp_path: Path, training_manifest_factory, registered: bool
) -> None:
    manifest = training_manifest_factory()
    if not registered:
        manifest = replace(manifest, model=replace(manifest.model, model_version=None))
    path = tmp_path / "manifest.json"
    manifest.write(path)
    assert TrainingManifest.read(path) == manifest
    assert set(json.loads(path.read_text())) == {
        "run_id",
        "use_case",
        "model",
        "prediction",
    }


@pytest.mark.unit
def test_multiclass_manifest_round_trip(
    tmp_path: Path, training_manifest_factory
) -> None:
    manifest = training_manifest_factory()
    manifest = replace(
        manifest,
        training=replace(
            manifest.training,
            target_classes=(0, 1, 2),
            class_selection_strategy="argmax",
            threshold=None,
        ),
    )
    path = tmp_path / "manifest.json"
    manifest.write(path)
    assert TrainingManifest.read(path) == manifest


@pytest.mark.unit
@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("root", "run_id", ""),
        ("model", "version", 0),
        ("model", "id", ""),
        ("prediction", "target_classes", [0, 0]),
        ("prediction", "class_selection_strategy", "argmax"),
        ("prediction", "threshold", float("nan")),
        ("prediction", "threshold", True),
        ("prediction", "threshold", 1.1),
    ],
)
def test_manifest_rejects_invalid_data(
    tmp_path: Path, training_manifest_factory, section: str, key: str, value
) -> None:
    payload = training_manifest_factory().to_dict()
    target = payload if section == "root" else payload[section]
    target[key] = value
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        TrainingManifest.read(path)


@pytest.mark.unit
def test_multiclass_manifest_rejects_threshold(
    tmp_path: Path, training_manifest_factory
) -> None:
    payload = training_manifest_factory().to_dict()
    payload["prediction"].update(
        target_classes=[0, 1, 2], class_selection_strategy="argmax", threshold=0.5
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="multiclass"):
        TrainingManifest.read(path)
