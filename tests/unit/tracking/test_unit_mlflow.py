"""Test MLflow tracking utilities."""

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlflow
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from mlflow.exceptions import MlflowException
from pydantic import BaseModel

import mlkit.tracking.mlflow as tracking
from mlkit.config.schemas import (
    TrainingConfig,
)
from mlkit.models.features import IdentityFeatureBuilder
from mlkit.tracking import log_shap_plots
from mlkit.training import TrainingResult
from mlkit.use_cases import UseCase


def test_serialize_target_values_is_canonical() -> None:
    assert (
        tracking.serialize_target_values({"b": [2, 1], "a": 1}) == '{"a":1,"b":[2,1]}'
    )


def test_training_tracker_log_context_logs_git_and_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = tracking.TrainingTracker(
        run_id="run-1",
        run_name="training",
        start_time=0,
    )
    set_tags = MagicMock()
    log_params = MagicMock()
    set_tag = MagicMock()
    monkeypatch.setattr(tracking.mlflow, "set_tags", set_tags)
    monkeypatch.setattr(tracking.mlflow, "set_tag", set_tag)
    monkeypatch.setattr(tracking.mlflow, "log_params", log_params)
    monkeypatch.setattr(
        tracking.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="abc123\n"),
    )
    monkeypatch.setenv("DVC_EXP_NAME", "experiment")
    monkeypatch.setenv("DVC_EXP_REV", "revision")

    tracker.log_context(
        config_file=Path("config.yaml"),
        model_alias="lr",
        split_name="temporal",
        split_metadata={"cutoff": "2026-01-01"},
    )

    set_tags.assert_called_once()
    set_tag.assert_any_call("git_commit", "abc123")
    set_tag.assert_any_call("dvc_experiment_name", "experiment")
    set_tag.assert_any_call("dvc_experiment_revision", "revision")
    log_params.assert_called_once_with({"cutoff": "2026-01-01"})


def test_training_tracker_publish_manifest_stages_only_until_success(
    tmp_path: Path,
) -> None:
    tracker = tracking.TrainingTracker("run-1", "training", 0)
    manifest_path = tmp_path / "manifest.json"
    tracker.stage_manifest('{"run":"run-1"}', manifest_path)

    assert not manifest_path.exists()
    tracker.publish_manifest()
    assert manifest_path.read_text(encoding="utf-8") == '{"run":"run-1"}'


def test_training_tracker_log_documentation_logs_facts_card_and_target_transform(
    binary_use_case: UseCase,
    mock_training_result: TrainingResult,
    config_factory: Callable[..., TrainingConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = tracking.TrainingTracker("run-1", "training", 0)
    model_info = SimpleNamespace(
        model_uri="runs:/run-1/model",
        model_uuid="model-1",
    )
    log_dict = MagicMock()
    log_text = MagicMock()
    monkeypatch.setattr(tracking.mlflow, "log_dict", log_dict)
    monkeypatch.setattr(tracking.mlflow, "log_text", log_text)

    class FakeCardBuilder:
        def build(self, **kwargs):
            assert kwargs["context"].run_id == "run-1"
            return "# Model Card"

    monkeypatch.setattr(tracking, "ModelCardBuilder", FakeCardBuilder)
    config = replace(
        config_factory(),
        register_model=True,
        promotion=replace(config_factory().promotion, enabled=True),
    )

    card = tracker.log_documentation(
        use_case=binary_use_case,
        config=config,
        result=mock_training_result,
        split_metadata={"cutoff": "2026-01-31"},
        model_info=model_info,
        model_name="churn-risk",
        model_version=7,
        promotion_decision={"decision": "promote"},
    )

    assert card == "# Model Card"
    facts = log_dict.call_args.kwargs["dictionary"]
    assert facts["run"]["id"] == "run-1"
    assert facts["model"]["version"] == 7
    assert facts["data"]["split_metadata"] == {"cutoff": "2026-01-31"}
    assert facts["lifecycle"]["promotion_enabled"] is True
    log_text.assert_called_once_with(
        text="# Model Card",
        artifact_file="documentation/model_card.md",
    )


def test_training_run_success_and_failure_update_mlflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(tracking, "setup_local_experiment", lambda **kwargs: "123")
    experiment = SimpleNamespace(artifact_location=str(tmp_path))
    monkeypatch.setattr(tracking.mlflow, "get_experiment", lambda _: experiment)
    monkeypatch.setattr(
        tracking.mlflow, "get_tracking_uri", lambda: "sqlite:///test.db"
    )
    monkeypatch.setattr(
        tracking.mlflow,
        "start_run",
        lambda **kwargs: SimpleNamespace(
            info=SimpleNamespace(run_id="run-1", start_time=0)
        ),
    )
    end_run = MagicMock()
    monkeypatch.setattr(tracking.mlflow, "end_run", end_run)

    with tracking.training_run(
        experiment_name="test",
        run_name="training",
        tracking_uri="sqlite:///test.db",
        artifact_dir=tmp_path,
    ) as tracker:
        tracker.stage_manifest("{}", tmp_path / "manifest.json")

    end_run.assert_called_once_with(status="FINISHED")
    assert (tmp_path / "manifest.json").read_text(encoding="utf-8") == "{}"

    end_run.reset_mock()
    mark_failed = MagicMock()
    monkeypatch.setattr(tracking, "_mark_run_failed", mark_failed)
    with (
        pytest.raises(RuntimeError, match="training failed"),
        tracking.training_run(
            experiment_name="test",
            run_name="training",
            tracking_uri="sqlite:///test.db",
            artifact_dir=tmp_path,
        ),
    ):
        raise RuntimeError("training failed")
    end_run.assert_called_once_with(status="FAILED")


def test_shap_logging_handles_all_classes_and_closes_figures(
    multiclass_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_factory()
    data = pd.DataFrame({name: [1, 2] for name in multiclass_use_case.feature_columns})
    figures = []

    def plots(*args, **kwargs):
        figures.extend([plt.figure(), plt.figure()])
        return [
            SimpleNamespace(fold=i, figure=figure)
            for i, figure in enumerate(figures[-2:])
        ]

    generate = MagicMock(side_effect=plots)
    log_figure = MagicMock()
    monkeypatch.setattr(tracking, "shap_beeswarm", generate)
    monkeypatch.setattr(mlflow, "log_figure", log_figure)
    set_tag = MagicMock()
    monkeypatch.setattr(mlflow, "set_tag", set_tag)
    log_shap_plots(
        model=MagicMock(),
        fit_df=data,
        validation_df=data,
        use_case=multiclass_use_case,
        config=config,
    )
    assert [call.kwargs["class_label"] for call in generate.call_args_list] == list(
        multiclass_use_case.class_labels
    )
    assert all(call.kwargs["max_samples"] == 25 for call in generate.call_args_list)
    assert log_figure.call_count == 2 * len(multiclass_use_case.class_labels)
    assert log_figure.call_args_list[0].args[1] == "shap/class_0_fold_0.png"
    assert all(not plt.fignum_exists(figure.number) for figure in figures)
    set_tag.assert_called_with("shap_status", "complete")


def test_shap_failure_is_recorded_and_figures_closed(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = pd.DataFrame({name: [1, 2] for name in binary_use_case.feature_columns})
    figure = plt.figure()
    monkeypatch.setattr(
        tracking,
        "shap_beeswarm",
        MagicMock(return_value=[SimpleNamespace(fold=None, figure=figure)]),
    )
    monkeypatch.setattr(
        mlflow, "log_figure", MagicMock(side_effect=RuntimeError("failure"))
    )
    set_tag = MagicMock()
    log_dict = MagicMock()
    monkeypatch.setattr(mlflow, "set_tag", set_tag)
    monkeypatch.setattr(mlflow, "log_dict", log_dict)
    log_shap_plots(
        model=MagicMock(),
        fit_df=data,
        validation_df=data,
        use_case=binary_use_case,
        config=config_factory(),
    )
    assert "SHAP generation or logging failed" in caplog.text
    assert not plt.fignum_exists(figure.number)
    set_tag.assert_called_with("shap_status", "failed")
    log_dict.assert_called_once()


def test_setup_local_experiment_returns_new_experiment_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mock_set_tracking_uri = MagicMock()
    monkeypatch.setattr(tracking.mlflow, "set_tracking_uri", mock_set_tracking_uri)
    monkeypatch.setattr(
        tracking.mlflow, "create_experiment", lambda *args, **kwargs: "123"
    )

    mock_set_experiment = MagicMock()
    monkeypatch.setattr(tracking.mlflow, "set_experiment", mock_set_experiment)

    experiment_id = tracking.setup_local_experiment(
        "test",
        tracking_uri="sqlite:///unit-test.db",
        artifact_dir=tmp_path / "artifacts",
    )

    assert experiment_id == "123"
    mock_set_tracking_uri.assert_called_once_with("sqlite:///unit-test.db")
    mock_set_experiment.assert_called_once()


def test_setup_local_experiment_returns_existing_experiment_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mock_set_tracking_uri = MagicMock()
    monkeypatch.setattr(tracking.mlflow, "set_tracking_uri", mock_set_tracking_uri)

    # Simulate MLflow reporting that the experiment already exists.
    def raise_exc(*args, **kwargs):
        raise MlflowException("experiment already exists")

    monkeypatch.setattr(tracking.mlflow, "create_experiment", raise_exc)

    mock_experiment = MagicMock()
    mock_experiment.experiment_id = "123"
    monkeypatch.setattr(
        tracking.mlflow, "get_experiment_by_name", lambda _: mock_experiment
    )

    mock_set_experiment = MagicMock()
    monkeypatch.setattr(tracking.mlflow, "set_experiment", mock_set_experiment)

    experiment_id = tracking.setup_local_experiment(
        "test",
        tracking_uri="sqlite:///unit-test.db",
        artifact_dir=tmp_path / "artifacts",
    )

    assert experiment_id == "123"
    mock_set_tracking_uri.assert_called_once_with("sqlite:///unit-test.db")
    mock_set_experiment.assert_called_once_with(experiment_id="123")


def test_log_experiment_result_logs_metrics_parameters_model_and_artifacts(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    sample_config_yaml: Path,
    mock_training_result: TrainingResult,
    config_factory: Callable[..., TrainingConfig],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    # Mock MLflow logging components and verify each category is logged (at least) once.
    mock_log_metrics = MagicMock()
    mock_log_params = MagicMock()
    mock_set_tags = MagicMock()
    mock_log_model = MagicMock()
    mock_log_artifact = MagicMock()
    mock_log_figure = MagicMock()
    mock_log_param = MagicMock()

    monkeypatch.setattr(tracking.mlflow, "log_metrics", mock_log_metrics)
    monkeypatch.setattr(tracking.mlflow, "log_param", mock_log_param)
    monkeypatch.setattr(tracking.mlflow, "log_params", mock_log_params)
    monkeypatch.setattr(tracking.mlflow, "set_tags", mock_set_tags)
    monkeypatch.setattr(tracking.mlflow.sklearn, "log_model", mock_log_model)
    monkeypatch.setattr(tracking.mlflow, "log_artifact", mock_log_artifact)
    monkeypatch.setattr(tracking.mlflow, "log_dict", MagicMock())
    monkeypatch.setattr(tracking.mlflow, "log_figure", mock_log_figure)

    mock_training_result.model_config["random_state"] = 26
    mock_training_result.early_stopping = {
        "enabled": True,
        "fits": [{"n_estimators_cap": 100, "best_iteration": 12}],
    }
    config = config_factory()
    config = replace(
        config,
        calibration=replace(config.calibration, method="sigmoid"),
        tuning=replace(config.tuning, enabled=True),
        register_model=True,
        promotion=replace(config.promotion, enabled=True),
    )
    tracking.log_experiment_result(
        use_case=binary_use_case,
        result=mock_training_result,
        config=config,
        config_file_path=sample_config_yaml,
    )

    mock_log_metrics.assert_called_once()
    mock_log_param.assert_any_call(
        "lightgbm_early_stopping",
        json.dumps(mock_training_result.early_stopping),
    )
    assert mock_log_params.call_count > 5
    logged_parameters = {
        name for call in mock_log_params.call_args_list for name in call.args[0]
    }
    logged_parameter_values = {
        name: value
        for call in mock_log_params.call_args_list
        for name, value in call.args[0].items()
    }
    assert logged_parameter_values["training_random_state"] == 42
    assert logged_parameter_values["random_state"] == 26
    assert logged_parameter_values["imputer_numeric"] == "mean"
    assert logged_parameter_values["calibration_method"] == "sigmoid"
    assert logged_parameter_values["class_selection_strategy"] == "max_f1"
    assert logged_parameter_values["model_tuning_enabled"] is True
    assert logged_parameter_values["model_registration_enabled"] is True
    assert logged_parameter_values["model_promotion_enabled"] is True
    assert not any(name.startswith("target_transform_") for name in logged_parameters)
    assert "class_threshold" in logged_parameters
    assert "promotion_weight_roc_auc" in logged_parameters
    assert "promotion_min_delta" in logged_parameters
    mock_set_tags.assert_called_once()
    mock_log_model.assert_called_once()
    mock_log_figure.assert_called_once_with(
        mock_training_result.calibration_figure,
        artifact_file="calibration/reliability_diagram.png",
    )
    assert mock_log_artifact.call_count >= 1
    assert "Logging training parameters and tags to MLflow." in caplog.text
    assert "Logging evaluation metrics to MLflow:" in caplog.text
    assert "Logging calibration reliability diagram to MLflow." in caplog.text
    assert "Logging fitted model pipeline to MLflow." in caplog.text
    assert "Logging training configuration artifact" in caplog.text


def test_log_experiment_result_uses_multiclass_strategy(
    multiclass_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    sample_config_yaml: Path,
    mock_training_result: TrainingResult,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    log_params = MagicMock()
    monkeypatch.setattr(tracking.mlflow, "log_params", log_params)
    for name in ("set_tags", "log_metrics", "log_figure", "log_artifact", "log_dict"):
        monkeypatch.setattr(tracking.mlflow, name, MagicMock())
    monkeypatch.setattr(tracking.mlflow.sklearn, "log_model", MagicMock())
    result = replace(mock_training_result, threshold=None, threshold_data="N/A")
    tracking.log_experiment_result(
        use_case=multiclass_use_case,
        result=result,
        config=config_factory(),
        config_file_path=sample_config_yaml,
    )
    params = {
        key: value
        for call in log_params.call_args_list
        for key, value in call.args[0].items()
    }
    assert params["class_selection_strategy"] == "argmax"
    assert "class_threshold" not in params


@pytest.mark.parametrize(
    ("name", "threshold"), [("binary_uc", None), ("multi_uc", 0.4)]
)
def test_log_experiment_result_rejects_inconsistent_threshold(
    binary_use_case: UseCase,
    multiclass_use_case: UseCase,
    name: str,
    threshold: float | None,
    sample_config_yaml: Path,
    mock_training_result: TrainingResult,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    with pytest.raises(ValueError, match="threshold"):
        tracking.log_experiment_result(
            use_case={
                case.name: case for case in (binary_use_case, multiclass_use_case)
            }[name],
            result=replace(mock_training_result, threshold=threshold),
            config=config_factory(),
            config_file_path=sample_config_yaml,
        )


def test_log_experiment_result_trusts_selected_use_case_feature_builder(
    monkeypatch: pytest.MonkeyPatch,
    sample_config_yaml: Path,
    mock_training_result: TrainingResult,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    class InputFeatures(BaseModel):
        value: float

    feature_builder_factory = MagicMock(return_value=IdentityFeatureBuilder())
    use_case = UseCase(
        name="alternate",
        description="Alternate use case",
        task="classification",
        target_column="label",
        time_column="event_date",
        feature_schema=InputFeatures,
        feature_builder_factory=feature_builder_factory,
    )
    config = config_factory()
    mock_training_result.trained_pipeline.steps[0] = (
        "features",
        IdentityFeatureBuilder(),
    )
    mock_log_model = MagicMock()

    monkeypatch.setattr(tracking.mlflow, "log_params", MagicMock())
    monkeypatch.setattr(tracking.mlflow, "set_tags", MagicMock())
    monkeypatch.setattr(tracking.mlflow, "log_metrics", MagicMock())
    monkeypatch.setattr(tracking.mlflow, "log_figure", MagicMock())
    monkeypatch.setattr(tracking.mlflow, "log_artifact", MagicMock())
    monkeypatch.setattr(tracking.mlflow, "log_dict", MagicMock())
    monkeypatch.setattr(tracking.mlflow.sklearn, "log_model", mock_log_model)

    tracking.log_experiment_result(
        use_case=use_case,
        result=mock_training_result,
        config=config,
        config_file_path=sample_config_yaml,
    )

    expected_trusted_type = (
        f"{IdentityFeatureBuilder.__module__}.{IdentityFeatureBuilder.__name__}"
    )
    trusted_types = mock_log_model.call_args.kwargs["skops_trusted_types"]
    assert expected_trusted_type in trusted_types
    assert not any(
        "ChurnFeatureBuilder" in trusted_type for trusted_type in trusted_types
    )
    feature_builder_factory.assert_called_once()
