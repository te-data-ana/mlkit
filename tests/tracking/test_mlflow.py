import json
import logging
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlflow
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic import BaseModel
from sklearn.calibration import CalibratedClassifierCV

import mlkit.tracking.mlflow as tracking
from mlkit.config.schemas import (
    EarlyStoppingConfig,
    FeatureSelectionConfig,
    ModelConfig,
    ShapConfig,
    TargetTransformConfig,
    TrainingConfig,
)
from mlkit.models import build_model_pipeline, create_model
from mlkit.models.features import IdentityFeatureBuilder
from mlkit.tracking import log_shap_plots
from mlkit.training import TrainingResult
from mlkit.training.model_training import train_model
from mlkit.use_cases import UseCase


@pytest.mark.integration
@pytest.mark.parametrize(
    ("transform", "expected_facts", "expected_rows"),
    [
        (
            TargetTransformConfig(name="none"),
            {"name": "none"},
            ["| Transformation | none |"],
        ),
        (
            TargetTransformConfig(name="log"),
            {"name": "log"},
            ["| Transformation | log |"],
        ),
        (
            TargetTransformConfig(name="log1p"),
            {"name": "log1p"},
            ["| Transformation | log1p |"],
        ),
        (
            TargetTransformConfig(name="logit", lower=-1, upper=8, epsilon=0.0001),
            {"name": "logit", "lower": -1, "upper": 8, "epsilon": 0.0001},
            [
                "| Transformation | logit |",
                "| Lower Bound | -1 |",
                "| Upper Bound | 8 |",
                "| Epsilon | 0.0001 |",
            ],
        ),
        (
            TargetTransformConfig(
                name="custom", forward="numpy:log1p", inverse="numpy:expm1"
            ),
            {"name": "custom", "forward": "numpy:log1p", "inverse": "numpy:expm1"},
            [
                "| Transformation | custom |",
                "| Forward Function | numpy:log1p |",
                "| Inverse Function | numpy:expm1 |",
            ],
        ),
    ],
)
def test_logged_target_transform_can_be_reloaded(
    tmp_path: Path,
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
    sample_config_yaml: Path,
    mlflow_test_setup: dict[str, object],
    transform: TargetTransformConfig,
    expected_facts: dict[str, str | float],
    expected_rows: list[str],
) -> None:
    rows = regression_data_factory(20)
    config = TrainingConfig(model=ModelConfig("dummy", {}), target_transform=transform)
    result = train_model(
        regression_use_case, config, rows.iloc[:12], rows.iloc[12:16], rows.iloc[16:]
    )
    experiment_id = tracking.setup_local_experiment(
        experiment_name=f"transform-{transform.name}",
        tracking_uri=str(mlflow_test_setup["tracking_uri"]),
        artifact_dir=tmp_path / "artifacts",
    )
    with mlflow.start_run(experiment_id=experiment_id) as run:
        info = tracking.log_experiment_result(
            use_case=regression_use_case,
            result=result,
            config=config,
            config_file_path=sample_config_yaml,
        )
        tracker = tracking.TrainingTracker(
            run.info.run_id, "transform-test", run.info.start_time
        )
        tracker.log_documentation(
            use_case=regression_use_case,
            config=config,
            result=result,
            split_metadata={"split_strategy": "random"},
            model_info=info,
            model_name="transform-model",
            model_version=None,
            promotion_decision={},
            manifest_path=None,
        )
        reloaded = mlflow.sklearn.load_model(info.model_uri)
    client = MlflowClient(tracking_uri=str(mlflow_test_setup["tracking_uri"]))
    params = client.get_run(run.info.run_id).data.params
    assert {
        key: value
        for key, value in params.items()
        if key.startswith("target_transform_")
    } == {
        f"target_transform_{key}": str(value) for key, value in expected_facts.items()
    }
    facts_path = Path(
        client.download_artifacts(run.info.run_id, "documentation/training_facts.json")
    )
    assert (
        json.loads(facts_path.read_text())["training"]["target_transform"]
        == expected_facts
    )
    config_path = Path(
        client.download_artifacts(run.info.run_id, "config/resolved_training.json")
    )
    assert json.loads(config_path.read_text())["target_transform"] == asdict(transform)
    card_path = Path(
        client.download_artifacts(run.info.run_id, "documentation/model_card.md")
    )
    card = card_path.read_text()
    section = card.split("## Target Transformation", 1)[1].split(
        "## Model Features", 1
    )[0]
    assert [line for line in section.splitlines() if line.startswith("|")] == [
        "| Property | Value |",
        "|----------|-------|",
        *expected_rows,
    ]
    assert (
        "Predictions and regression metrics are on the original target scale." in card
    )
    X = rows.iloc[16:].loc[:, list(regression_use_case.feature_columns)]
    np.testing.assert_allclose(reloaded.predict(X), result.trained_pipeline.predict(X))


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
def test_logged_early_stopping_model_can_be_reloaded(
    tmp_path: Path,
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
    sample_config_yaml: Path,
    mlflow_test_setup: dict[str, object],
) -> None:
    rows = regression_data_factory(100)
    config = TrainingConfig(
        model=ModelConfig(
            "lgbm",
            {"n_estimators": 15, "verbosity": -1},
            EarlyStoppingConfig(stopping_rounds=3),
        ),
        target_transform=TargetTransformConfig(name="log1p"),
    )
    result = train_model(
        use_case=regression_use_case,
        config=config,
        fit_df=rows.iloc[:70],
        validation_df=rows.iloc[70:85],
        test_df=rows.iloc[85:],
    )
    experiment_id = tracking.setup_local_experiment(
        experiment_name="early-stopping",
        tracking_uri=str(mlflow_test_setup["tracking_uri"]),
        artifact_dir=tmp_path / "artifacts",
    )
    with mlflow.start_run(experiment_id=experiment_id) as run:
        info = tracking.log_experiment_result(
            use_case=regression_use_case,
            result=result,
            config=config,
            config_file_path=sample_config_yaml,
        )
        tracker = tracking.TrainingTracker(
            run.info.run_id, "early-test", run.info.start_time
        )
        tracker.log_documentation(
            use_case=regression_use_case,
            config=config,
            result=result,
            split_metadata={"split_strategy": "random"},
            model_info=info,
            model_name="early-model",
            model_version=None,
            promotion_decision={},
            manifest_path=None,
        )
        restored = mlflow.sklearn.load_model(info.model_uri)
    client = MlflowClient(tracking_uri=str(mlflow_test_setup["tracking_uri"]))
    logged = json.loads(
        client.get_run(run.info.run_id).data.params["lightgbm_early_stopping"]
    )
    assert logged == result.early_stopping
    facts = Path(
        client.download_artifacts(run.info.run_id, "documentation/training_facts.json")
    )
    assert json.loads(facts.read_text())["training"]["early_stopping"] == logged
    X = rows.iloc[85:].loc[:, list(regression_use_case.feature_columns)]
    np.testing.assert_allclose(restored.predict(X), result.trained_pipeline.predict(X))


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize(
    ("enabled", "method"), [(False, "none"), (True, "sigmoid"), (True, "isotonic")]
)
def test_logged_lightgbm_classifier_can_be_reloaded(
    tmp_path: Path,
    binary_use_case: UseCase,
    temporal_sample_training_df: pd.DataFrame,
    sample_config_yaml: Path,
    mlflow_test_setup: dict[str, object],
    enabled: bool,
    method: str,
) -> None:
    use_case = replace(
        binary_use_case, split_strategy="stratified_random", time_column=None
    )
    rows = pd.concat([temporal_sample_training_df] * 16, ignore_index=True)
    config = TrainingConfig(
        model=ModelConfig(
            "lgbm",
            {"n_estimators": 10, "verbosity": -1},
            EarlyStoppingConfig(enabled=enabled, stopping_rounds=3),
        )
    )
    result = train_model(
        use_case=use_case,
        config=config,
        fit_df=rows.iloc[:120],
        validation_df=rows.iloc[120:140],
        test_df=rows.iloc[140:],
        calibration_method=method,
    )
    experiment_id = tracking.setup_local_experiment(
        experiment_name="lightgbm-classifier",
        tracking_uri=str(mlflow_test_setup["tracking_uri"]),
        artifact_dir=tmp_path / "artifacts",
    )
    with mlflow.start_run(experiment_id=experiment_id):
        info = tracking.log_experiment_result(
            use_case=use_case,
            result=result,
            config=config,
            config_file_path=sample_config_yaml,
        )
        restored = mlflow.sklearn.load_model(info.model_uri)
    X = rows.iloc[140:].loc[:, list(use_case.feature_columns)]
    np.testing.assert_allclose(
        restored.predict_proba(X), result.trained_pipeline.predict_proba(X)
    )


@pytest.mark.integration
@pytest.mark.parametrize("write_manifest", [True, False])
def test_training_run_logs_card_and_publishes_manifest(
    tmp_path: Path,
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    mock_training_result: TrainingResult,
    mlflow_test_setup: dict[str, object],
    write_manifest: bool,
) -> None:
    config = config_factory()
    result = mock_training_result
    result.model_config = {"model_name": "LogisticRegression"}
    result.metrics = {
        name: 0.8
        for name in (
            "roc_auc",
            "pr_auc",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "brier_score",
            "calibration_error",
        )
    }
    manifest_path = tmp_path / "manifests" / "model.json"
    tracking_uri = str(mlflow_test_setup["tracking_uri"])
    with tracking.training_run(
        "documentation-test", "example", tracking_uri, tmp_path / "artifacts"
    ) as tracker:
        run_id = tracker.run_id
        tracker.log_documentation(
            use_case=binary_use_case,
            config=config,
            result=result,
            split_metadata={"split_strategy": "temporal"},
            model_info=SimpleNamespace(
                model_uri="models:/m-example", model_uuid="m-example"
            ),
            model_name="example",
            model_version=None,
            promotion_decision={},
            manifest_path=manifest_path if write_manifest else None,
        )
        assert not manifest_path.exists()
    client = MlflowClient(tracking_uri=tracking_uri)
    assert client.get_run(run_id).info.status == "FINISHED"
    card_path = Path(client.download_artifacts(run_id, "documentation/model_card.md"))
    card = card_path.read_text(encoding="utf-8")
    assert "# Model Card" in card
    assert "## Target Transformation" not in card
    facts_path = Path(
        client.download_artifacts(run_id, "documentation/training_facts.json")
    )
    assert "target_transform" not in json.loads(facts_path.read_text())["training"]
    assert manifest_path.exists() is write_manifest
    if write_manifest:
        artifact = Path(client.download_artifacts(run_id, "manifest/model.json"))
        assert artifact.read_bytes() == manifest_path.read_bytes()


@pytest.mark.integration
def test_manifest_publication_failure_marks_run_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mlflow_test_setup: dict[str, object],
) -> None:
    tracking_uri = str(mlflow_test_setup["tracking_uri"])
    manifest_path = tmp_path / "manifests" / "model.json"
    with (
        pytest.raises(OSError, match="disk failure"),
        tracking.training_run(
            "publication-test", "example", tracking_uri, tmp_path / "artifacts"
        ) as tracker,
    ):
        run_id = tracker.run_id
        tracker._manifest_path = manifest_path
        tracker._manifest_text = "{}"
        monkeypatch.setattr(
            tracking.os, "replace", MagicMock(side_effect=OSError("disk failure"))
        )
    assert (
        MlflowClient(tracking_uri=tracking_uri).get_run(run_id).info.status == "FAILED"
    )
    assert not manifest_path.exists()
    assert list(manifest_path.parent.iterdir()) == []


@pytest.mark.integration
def test_training_failure_marks_run_failed(
    tmp_path: Path, mlflow_test_setup: dict[str, object]
) -> None:
    tracking_uri = str(mlflow_test_setup["tracking_uri"])
    with (
        pytest.raises(RuntimeError, match="training failed"),
        tracking.training_run(
            "failure-test", "example", tracking_uri, tmp_path / "artifacts"
        ) as tracker,
    ):
        run_id = tracker.run_id
        raise RuntimeError("training failed")
    assert (
        MlflowClient(tracking_uri=tracking_uri).get_run(run_id).info.status == "FAILED"
    )


@pytest.mark.integration
def test_finalization_failure_does_not_publish_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mlflow_test_setup: dict[str, object],
) -> None:
    tracking_uri = str(mlflow_test_setup["tracking_uri"])
    manifest_path = tmp_path / "manifests" / "model.json"
    original_end_run = mlflow.end_run

    def fail_finalization(status: str) -> None:
        original_end_run(status="FAILED")
        raise RuntimeError("finalization failed")

    with (
        pytest.raises(RuntimeError, match="finalization failed"),
        tracking.training_run(
            "finalization-test", "example", tracking_uri, tmp_path / "artifacts"
        ) as tracker,
    ):
        run_id = tracker.run_id
        tracker._manifest_path = manifest_path
        tracker._manifest_text = "{}"
        monkeypatch.setattr(mlflow, "end_run", fail_finalization)
    assert (
        MlflowClient(tracking_uri=tracking_uri).get_run(run_id).info.status == "FAILED"
    )
    assert not manifest_path.exists()


@pytest.mark.integration
def test_selected_model_and_shap_artifacts_round_trip(
    random_use_case: UseCase,
    tmp_path: Path,
    sample_config_yaml: Path,
    sample_training_df: pd.DataFrame,
    config_factory: Callable[..., TrainingConfig],
    mlflow_test_setup: dict[str, object],
) -> None:
    config = replace(
        config_factory(model_alias="dt"),
        calibration=replace(config_factory().calibration, method="sigmoid"),
        feature_selection=FeatureSelectionConfig(
            enabled=True, threshold=-1.0, n_repeats=1
        ),
        shap=ShapConfig(max_background=3, max_samples=3),
    )
    data = pd.concat([sample_training_df] * 8, ignore_index=True)
    fit, validation, test = data.iloc[:60], data.iloc[60:70], data.iloc[70:]
    result = train_model(
        random_use_case, config, fit, validation, test, calibration_method="sigmoid"
    )
    experiment_id = tracking.setup_local_experiment(
        experiment_name="selected-model",
        tracking_uri=str(mlflow_test_setup["tracking_uri"]),
        artifact_dir=tmp_path / "artifacts",
    )
    with mlflow.start_run(experiment_id=experiment_id) as run:
        tracking.log_shap_plots(
            model=result.trained_pipeline,
            fit_df=fit,
            validation_df=validation,
            use_case=random_use_case,
            config=config,
        )
        info = tracking.log_experiment_result(
            use_case=random_use_case,
            result=result,
            config=config,
            config_file_path=sample_config_yaml,
        )
        loaded = mlflow.sklearn.load_model(info.model_uri)
    inputs = test.loc[:, list(random_use_case.feature_columns)]
    np.testing.assert_allclose(
        loaded.predict_proba(inputs), result.trained_pipeline.predict_proba(inputs)
    )
    client = MlflowClient(tracking_uri=str(mlflow_test_setup["tracking_uri"]))
    artifacts = client.list_artifacts(run_id=run.info.run_id, path="shap")
    assert len(artifacts) == 3
    assert all(artifact.path.endswith(".png") for artifact in artifacts)
    assert client.get_run(run.info.run_id).data.tags["shap_status"] == "complete"
    assert client.list_artifacts(run.info.run_id, "feature_selection")[0].path.endswith(
        "importances.json"
    )


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
def test_setup_local_experiment_returns_new_experiment_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        tracking.mlflow, "create_experiment", lambda *args, **kwargs: "123"
    )

    mock_set_experiment = MagicMock()
    monkeypatch.setattr(tracking.mlflow, "set_experiment", mock_set_experiment)

    experiment_id = tracking.setup_local_experiment(
        "test",
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_dir=tmp_path / "artifacts",
    )

    assert experiment_id == "123"
    mock_set_experiment.assert_called_once()


@pytest.mark.unit
def test_setup_local_experiment_returns_existing_experiment_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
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
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_dir=tmp_path / "artifacts",
    )

    assert experiment_id == "123"


@pytest.mark.unit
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

    mock_training_result.model_config["random_state"] = 42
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
    assert logged_parameter_values["training_random_state"] == 26
    assert logged_parameter_values["random_state"] == 42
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


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.integration
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_logged_calibrated_model_can_be_reloaded(
    binary_use_case: UseCase,
    method: str,
    tmp_path: Path,
    sample_config_yaml: Path,
    sample_training_df: pd.DataFrame,
    config_factory: Callable[..., TrainingConfig],
    mlflow_test_setup: dict[str, object],
) -> None:
    use_case = binary_use_case
    config = config_factory(model_alias="lr")
    config.calibration.n_splits = 2
    config.calibration.method = method
    train_df = sample_training_df.copy()
    train_df["reference_date"] = pd.date_range(
        "2026-01-01",
        periods=len(train_df),
    )
    test_df = sample_training_df.copy()
    test_df["reference_date"] = pd.date_range(
        "2026-03-22",
        periods=len(test_df),
    )
    classifier, model_config = create_model(
        task=use_case.task,
        model_alias=config.model.model_alias,
        model_params=config.model.model_params,
        n_jobs=1,
    )
    pipeline = build_model_pipeline(
        model=classifier,
        feature_builder=use_case.build_feature_builder(),
        num_impute_strategy=config.preprocessing.numeric_impute_strategy,
        cat_impute_strategy=config.preprocessing.categorical_impute_strategy,
    )
    fitted_model = CalibratedClassifierCV(
        estimator=pipeline,
        method=method,
        cv=config.calibration.n_splits,
        n_jobs=1,
    ).fit(
        X=train_df.loc[:, list(use_case.feature_columns)],
        y=train_df[use_case.target_column],
    )
    fitted_pipeline = fitted_model.calibrated_classifiers_[0].estimator
    result = TrainingResult(
        trained_pipeline=fitted_model,
        metrics={"roc_auc": 0.8},
        model_config=model_config,
        feature_names_in=list(use_case.feature_columns),
        feature_names_out=(
            fitted_pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
        ),
        threshold=0.5,
        threshold_data="validation split",
        calibration_figure=Figure(),
    )
    config_path = tmp_path / f"{method}.yaml"
    config_path.write_text(
        sample_config_yaml.read_text(encoding="utf-8").replace(
            "n_splits: 3",
            "n_splits: 2",
        ),
        encoding="utf-8",
    )
    experiment_id = tracking.setup_local_experiment(
        experiment_name=f"calibration-{method}",
        tracking_uri=str(mlflow_test_setup["tracking_uri"]),
        artifact_dir=tmp_path / "artifacts",
    )

    with mlflow.start_run(experiment_id=experiment_id):
        model_info = tracking.log_experiment_result(
            use_case=use_case,
            result=result,
            config=config,
            config_file_path=config_path,
        )
        reloaded_model = mlflow.sklearn.load_model(model_info.model_uri)

    client = MlflowClient(tracking_uri=str(mlflow_test_setup["tracking_uri"]))
    logged_run = client.get_run(model_info.run_id)
    probabilities = reloaded_model.predict_proba(
        test_df.loc[:, list(use_case.feature_columns)]
    )

    assert probabilities.shape == (len(test_df), 2)
    assert logged_run.data.tags["threshold_selection"] == "validation split"
