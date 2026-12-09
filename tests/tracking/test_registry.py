import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from mlflow.exceptions import MlflowException

from mlkit.tracking.manifest import target_values_snapshot
from mlkit.tracking.registry import ModelRegistry
from mlkit.use_cases import ClassTargetValues, UseCase


def target_tags(use_case: UseCase) -> dict[str, str]:
    return {
        "task": use_case.task,
        "target_column": use_case.target_column,
        "target_values": json.dumps(
            target_values_snapshot(use_case), sort_keys=True, separators=(",", ":")
        ),
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("source_run_id", "model_uri"),
    [("other-run", "runs:/run-123/model"), ("run-123", "models:/other")],
)
def test_manifest_rejects_logged_model_identity_mismatch(
    registry: ModelRegistry,
    training_manifest_factory,
    source_run_id: str,
    model_uri: str,
) -> None:
    registry.client.get_logged_model.return_value.source_run_id = source_run_id
    registry.client.get_logged_model.return_value.model_uri = model_uri
    with pytest.raises(ValueError, match="Logged model does not match"):
        registry.validate_manifest_identity(training_manifest_factory())


@pytest.mark.unit
def test_manifest_rejects_changed_run_threshold(
    registry: ModelRegistry, training_manifest_factory, binary_use_case: UseCase
) -> None:
    manifest = training_manifest_factory()
    registry.client.get_logged_model.return_value.source_run_id = manifest.run.run_id
    registry.client.get_logged_model.return_value.model_uri = (
        manifest.model.model_reference.model_uri
    )
    run = registry.client.get_run.return_value
    run.data.tags = {
        "use_case_name": manifest.model.use_case,
        "num_classes": "2",
        **target_tags(binary_use_case),
    }
    run.data.params = {"class_selection_strategy": "max_f1", "class_threshold": "0.9"}
    with pytest.raises(ValueError, match="threshold does not match"):
        registry.validate_manifest_identity(manifest)


@pytest.mark.unit
def test_multiclass_comparison_requires_matching_metric_contract(
    registry: ModelRegistry, multiclass_use_case: UseCase
) -> None:
    registry.client.get_run.return_value.data.tags = {
        "use_case_name": "multi_uc",
        "num_classes": "3",
        "split_name": "s",
        **target_tags(multiclass_use_case),
    }
    registry.client.get_run.return_value.data.metrics = {"roc_auc": 0.8}
    assert registry.get_comparable_metrics(
        run_id="run",
        expected_use_case=multiclass_use_case,
        split_name="s",
        split_metadata={},
    ) == {"roc_auc": 0.8}
    with pytest.raises(ValueError, match="contract"):
        registry.get_comparable_metrics(
            run_id="run",
            expected_use_case=replace(
                multiclass_use_case, target_values=ClassTargetValues((0, 2, 1))
            ),
            split_name="s",
            split_metadata={},
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "fixture_name",
    ["binary_use_case", "multiclass_use_case", "regression_use_case"],
)
@pytest.mark.parametrize("mismatch", [None, "split", "metadata", "target"])
def test_comparison_contract_for_all_tasks(
    registry: ModelRegistry,
    request: pytest.FixtureRequest,
    fixture_name: str,
    mismatch: str | None,
) -> None:
    use_case: UseCase = request.getfixturevalue(fixture_name)
    run = registry.client.get_run.return_value
    run.data.tags = {
        "use_case_name": use_case.name,
        "split_name": "s",
        **target_tags(use_case),
    }
    if fixture_name == "binary_use_case":
        run.data.tags["num_classes"] = "2"
    if fixture_name == "multiclass_use_case":
        run.data.tags["num_classes"] = "3"
    run.data.metrics = {"metric": 0.4}
    run.data.params = {"split_seed": "42"}
    if mismatch == "split":
        run.data.tags["split_name"] = "other"
    elif mismatch == "metadata":
        run.data.params["split_seed"] = "43"
    elif mismatch == "target":
        run.data.tags["target_column"] = "other"

    kwargs = {
        "run_id": "champion-run",
        "expected_use_case": use_case,
        "split_name": "s",
        "split_metadata": {"split_seed": 42},
    }
    if mismatch is None:
        assert registry.get_comparable_metrics(**kwargs) == {"metric": 0.4}
        registry.client.get_run.assert_called_once_with(run_id="champion-run")
    else:
        with pytest.raises(ValueError):
            registry.get_comparable_metrics(**kwargs)


@pytest.mark.unit
@pytest.mark.parametrize("count", [None, "bad", "2"])
def test_comparison_rejects_bad_multiclass_count(
    registry: ModelRegistry, multiclass_use_case: UseCase, count: str | None
) -> None:
    run = registry.client.get_run.return_value
    run.data.tags = {
        "use_case_name": multiclass_use_case.name,
        "num_classes": count,
        **target_tags(multiclass_use_case),
    }
    with pytest.raises(ValueError, match="class count"):
        registry.get_comparable_metrics("run", multiclass_use_case, "s", {})


@pytest.mark.unit
def test_registry_registers_model_info_uri(
    registry: ModelRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_info = Mock(model_uri="models:/logged-model")
    registered_version = Mock()
    register_model = Mock(return_value=registered_version)
    monkeypatch.setattr(
        "mlkit.tracking.registry.mlflow.register_model",
        register_model,
    )

    version = registry.register_model(model_info=model_info, model_name="my_model")

    assert version is registered_version
    register_model.assert_called_once_with(
        model_uri="models:/logged-model",
        name="my_model",
    )


@pytest.mark.unit
def test_registry_set_alias_calls_mlflow_client(registry: ModelRegistry) -> None:
    registry.set_alias(
        model_name="my_model",
        model_alias="champion",
        model_version=5,
    )

    registry.client.set_registered_model_alias.assert_called_once_with(
        name="my_model",
        alias="champion",
        version=5,
    )


@pytest.mark.unit
def test_registry_get_model_version(registry: ModelRegistry) -> None:
    registry.get_model_version(
        model_name="my_model",
        model_version=3,
    )
    registry.client.get_model_version.assert_called_once_with(
        name="my_model",
        version="3",
    )


@pytest.mark.unit
def test_registry_loads_an_exact_model_version(
    registry: ModelRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_model = Mock(return_value=object())
    monkeypatch.setattr("mlkit.tracking.registry.mlflow.sklearn.load_model", load_model)

    registry.load_model_by_version(model_name="my_model", model_version=7)

    load_model.assert_called_once_with("models:/my_model/7")


@pytest.mark.unit
def test_registry_loads_registered_alias_with_its_threshold(
    binary_use_case: UseCase,
    registry: ModelRegistry,
) -> None:
    model_version = Mock(version="7", run_id="run-7")
    model = object()
    registry.get_model_version_by_alias = Mock(return_value=model_version)
    registry.load_model_by_version = Mock(return_value=model)
    registry.client.get_run.return_value.data.tags = {
        "use_case_name": "binary_uc",
        **target_tags(binary_use_case),
    }
    registry.client.get_run.return_value.data.params = {
        "class_selection_strategy": "max_f1",
        "class_threshold": "0.35",
    }

    loaded = registry.load_registered_model(
        model_name="my_model",
        expected_use_case=binary_use_case,
        model_alias="champion",
    )

    assert loaded.model is model
    assert loaded.model_version is model_version
    assert loaded.model_threshold == 0.35
    registry.get_model_version_by_alias.assert_called_once_with(
        model_name="my_model",
        model_alias="champion",
    )
    registry.load_model_by_version.assert_called_once_with(
        model_name="my_model",
        model_version=7,
    )
    registry.client.get_run.assert_called_once_with(run_id="run-7")


@pytest.mark.unit
def test_registry_loads_registered_version_with_its_threshold(
    binary_use_case: UseCase,
    registry: ModelRegistry,
) -> None:
    model_version_object = Mock(version="7", run_id="run-7")
    model = object()
    registry.get_model_version = Mock(return_value=model_version_object)
    registry.load_model_by_version = Mock(return_value=model)
    registry.client.get_run.return_value.data.tags = {
        "use_case_name": "binary_uc",
        **target_tags(binary_use_case),
    }
    registry.client.get_run.return_value.data.params = {
        "class_selection_strategy": "max_f1",
        "class_threshold": "0.35",
    }

    loaded = registry.load_registered_model(
        model_name="my_model",
        expected_use_case=binary_use_case,
        model_version=7,
    )

    assert loaded.model is model
    assert loaded.model_version is model_version_object
    assert loaded.model_threshold == 0.35
    registry.get_model_version.assert_called_once_with(
        model_name="my_model",
        model_version=7,
    )


@pytest.mark.unit
@pytest.mark.parametrize("model_id", ["model-123", None])
def test_registry_loads_manifest_with_one_version_and_run_lookup(
    binary_use_case: UseCase,
    registry: ModelRegistry,
    training_manifest_factory,
    model_id: str | None,
) -> None:
    manifest = training_manifest_factory()
    version = Mock(
        version=str(manifest.model.model_version),
        run_id=manifest.run.run_id,
        source=manifest.model.model_reference.model_uri,
        model_id=model_id,
    )
    registry.get_model_version = Mock(return_value=version)
    registry.load_model_by_version = Mock(return_value=object())
    logged = registry.client.get_logged_model.return_value
    logged.source_run_id = manifest.run.run_id
    logged.model_uri = manifest.model.model_reference.model_uri
    run = registry.client.get_run.return_value
    run.data.tags = {
        "use_case_name": binary_use_case.name,
        "num_classes": "2",
        **target_tags(binary_use_case),
    }
    run.data.params = {"class_selection_strategy": "max_f1", "class_threshold": "0.5"}

    loaded = registry.load_registered_model(
        model_name=manifest.model.model_name,
        expected_use_case=binary_use_case,
        model_version=manifest.model.model_version,
        manifest=manifest,
    )

    assert loaded.model_threshold == manifest.training.threshold
    registry.get_model_version.assert_called_once_with(
        model_name=manifest.model.model_name, model_version=manifest.model.model_version
    )
    registry.client.get_run.assert_called_once_with(run_id=manifest.run.run_id)
    registry.client.get_logged_model.assert_called_once_with(
        manifest.model.model_reference.model_uuid
    )
    registry.load_model_by_version.assert_called_once_with(
        model_name=manifest.model.model_name, model_version=manifest.model.model_version
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("version", "run_id", "source", "model_id"),
    [
        ("5", "run-123", "runs:/run-123/model", "model-123"),
        ("4", "wrong-run", "runs:/run-123/model", "model-123"),
        ("4", "run-123", "models:/other", "model-123"),
        ("4", "run-123", "runs:/run-123/model", "other-model"),
    ],
)
def test_registry_rejects_manifest_version_mismatch_before_loading(
    binary_use_case: UseCase,
    registry: ModelRegistry,
    training_manifest_factory,
    version: str,
    run_id: str,
    source: str,
    model_id: str,
) -> None:
    manifest = training_manifest_factory()
    registry.get_model_version = Mock(
        return_value=Mock(
            version=version, run_id=run_id, source=source, model_id=model_id
        )
    )
    registry.load_model_by_version = Mock()
    with pytest.raises(ValueError, match="Registered model does not match"):
        registry.load_registered_model(
            model_name=manifest.model.model_name,
            expected_use_case=binary_use_case,
            model_version=manifest.model.model_version,
            manifest=manifest,
        )
    registry.client.get_run.assert_not_called()
    registry.load_model_by_version.assert_not_called()


@pytest.mark.unit
def test_registry_rejects_manifest_threshold_mismatch_before_loading(
    binary_use_case: UseCase, registry: ModelRegistry, training_manifest_factory
) -> None:
    manifest = training_manifest_factory()
    registry.get_model_version = Mock(
        return_value=Mock(
            version=str(manifest.model.model_version),
            run_id=manifest.run.run_id,
            source=manifest.model.model_reference.model_uri,
            model_id=None,
        )
    )
    registry.load_model_by_version = Mock()
    logged = registry.client.get_logged_model.return_value
    logged.source_run_id = manifest.run.run_id
    logged.model_uri = manifest.model.model_reference.model_uri
    run = registry.client.get_run.return_value
    run.data.tags = {
        "use_case_name": binary_use_case.name,
        "num_classes": "2",
        **target_tags(binary_use_case),
    }
    run.data.params = {"class_selection_strategy": "max_f1", "class_threshold": "0.9"}

    with pytest.raises(ValueError, match="threshold does not match"):
        registry.load_registered_model(
            model_name=manifest.model.model_name,
            expected_use_case=binary_use_case,
            model_version=manifest.model.model_version,
            manifest=manifest,
        )
    registry.client.get_run.assert_called_once_with(run_id=manifest.run.run_id)
    registry.load_model_by_version.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("selector", ["alias", "version"])
def test_registry_loads_multiclass_strategy(
    multiclass_use_case: UseCase, registry: ModelRegistry, selector: str
) -> None:
    version = Mock(version="7", run_id="run-7")
    registry.get_model_version_by_alias = Mock(return_value=version)
    registry.get_model_version = Mock(return_value=version)
    registry.load_model_by_version = Mock(return_value=object())
    registry.client.get_run.return_value.data.tags = {
        "use_case_name": "multi_uc",
        "num_classes": "3",
        **target_tags(multiclass_use_case),
    }
    registry.client.get_run.return_value.data.params = {
        "class_selection_strategy": "argmax"
    }
    kwargs = (
        {"model_alias": "champion"} if selector == "alias" else {"model_version": 7}
    )
    loaded = registry.load_registered_model(
        model_name="students-model", expected_use_case=multiclass_use_case, **kwargs
    )
    assert loaded.model_threshold is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "params",
    [
        {"class_threshold": "0.35"},
        {"class_selection_strategy": "unknown", "class_threshold": "0.35"},
        {"class_selection_strategy": "argmax"},
        {"class_selection_strategy": "max_f1"},
        {"class_selection_strategy": "max_f1", "class_threshold": "nan"},
        {"class_selection_strategy": "max_f1", "class_threshold": "2"},
    ],
)
def test_registry_rejects_invalid_class_selection_metadata(
    binary_use_case: UseCase, registry: ModelRegistry, params: dict[str, str]
) -> None:
    registry.get_model_version = Mock(return_value=Mock(version="7", run_id="run-7"))
    registry.load_model_by_version = Mock()
    registry.client.get_run.return_value.data.tags = {
        "use_case_name": "binary_uc",
        **target_tags(binary_use_case),
    }
    registry.client.get_run.return_value.data.params = params
    with pytest.raises(ValueError, match="strategy|threshold"):
        registry.load_registered_model(
            model_name="my_model",
            expected_use_case=binary_use_case,
            model_version=7,
        )
    registry.load_model_by_version.assert_not_called()


@pytest.mark.unit
def test_registry_rejects_inconsistent_multiclass_metadata(
    multiclass_use_case: UseCase,
    registry: ModelRegistry,
) -> None:
    registry.get_model_version = Mock(return_value=Mock(version="7", run_id="run-7"))
    registry.client.get_run.return_value.data.tags = {
        "use_case_name": "multi_uc",
        "num_classes": "3",
        **target_tags(multiclass_use_case),
    }
    registry.client.get_run.return_value.data.params = {
        "class_selection_strategy": "argmax",
        "class_threshold": "0.3",
    }
    with pytest.raises(ValueError, match="multiclass metadata"):
        registry.load_registered_model(
            model_name="multi_uc-model",
            expected_use_case=multiclass_use_case,
            model_version=7,
        )


@pytest.mark.unit
def test_registry_requires_exactly_one_version_selector(
    binary_use_case: UseCase,
    registry: ModelRegistry,
) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        registry.load_registered_model(
            model_name="my_model",
            expected_use_case=binary_use_case,
        )


@pytest.mark.unit
def test_registry_rejects_mismatched_use_case_before_loading_model(
    binary_use_case: UseCase,
    registry: ModelRegistry,
) -> None:
    model_version = Mock(version="7", run_id="run-7")
    registry.get_model_version_by_alias = Mock(return_value=model_version)
    load_model = Mock()
    registry.load_model_by_version = load_model
    registry.client.get_run.return_value.data.tags = {
        "use_case_name": "binary_uc",
    }
    registry.client.get_run.return_value.data.params = {
        "class_threshold": "0.35",
    }

    with pytest.raises(ValueError, match="not selected use case 'alternate'"):
        registry.load_registered_model(
            model_name="my_model",
            expected_use_case=replace(binary_use_case, name="alternate"),
            model_alias="champion",
        )

    load_model.assert_not_called()


@pytest.mark.unit
def test_registry_rejects_runs_without_use_case_identity(
    binary_use_case: UseCase,
    registry: ModelRegistry,
) -> None:
    model_version = Mock(version="7", run_id="run-7")
    registry.get_model_version_by_alias = Mock(return_value=model_version)
    load_model = Mock()
    registry.load_model_by_version = load_model
    registry.client.get_run.return_value.data.tags = {
        "use_case_name": None,
    }
    registry.client.get_run.return_value.data.params = {"class_threshold": "0.35"}

    with pytest.raises(ValueError, match="does not record a use-case name"):
        registry.load_registered_model(
            model_name="my_model",
            expected_use_case=binary_use_case,
            model_alias="champion",
        )

    load_model.assert_not_called()


@pytest.mark.unit
def test_registry_update_model_description(registry: ModelRegistry) -> None:
    model_version = Mock()
    registry.client.update_model_version.return_value = model_version

    result = registry.update_model_description(
        model_name="my_model",
        model_version="3",
        description="Updated model card.",
    )

    registry.client.update_model_version.assert_called_once_with(
        name="my_model",
        version="3",
        description="Updated model card.",
    )

    assert result is model_version


@pytest.mark.unit
def test_registry_get_metrics_by_alias(registry: ModelRegistry) -> None:
    version = Mock()
    version.run_id = "abc"
    run = Mock()
    run.data.metrics = {"roc_auc": 0.84, "calibration_error": 0.09}
    registry.get_model_version_by_alias = Mock(return_value=version)
    registry.client.get_run.return_value = run

    metrics = registry.get_metrics_by_alias(
        model_name="my_model",
        model_alias="champion",
    )

    assert metrics == {"roc_auc": 0.84, "calibration_error": 0.09}


@pytest.mark.unit
def test_registry_returns_none_when_champion_alias_is_missing(
    registry: ModelRegistry,
) -> None:
    # Simulate MLflow reporting that no champion alias exists.
    registry.get_model_version_by_alias = Mock(
        side_effect=MlflowException("no model registered with alias='champion'")
    )

    champion = registry.get_champion_version(model_name="my_model")

    assert champion is None


@pytest.mark.unit
def test_registry_returns_champion_version_when_alias_exists(
    registry: ModelRegistry,
) -> None:
    champion = Mock()
    registry.get_model_version_by_alias = Mock(return_value=champion)

    result = registry.get_champion_version(model_name="my_model")

    assert result is champion
