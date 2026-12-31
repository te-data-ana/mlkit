import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlflow
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from mlflow import MlflowClient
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
    local_mlflow_uri: str,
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
        tracking_uri=local_mlflow_uri,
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
        )
        reloaded = mlflow.sklearn.load_model(info.model_uri)
    client = MlflowClient(tracking_uri=local_mlflow_uri)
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
    local_mlflow_uri: str,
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
        tracking_uri=local_mlflow_uri,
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
        )
        restored = mlflow.sklearn.load_model(info.model_uri)
    client = MlflowClient(tracking_uri=local_mlflow_uri)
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
    local_mlflow_uri: str,
    enabled: bool,
    method: str,
) -> None:
    use_case = replace(
        binary_use_case, split_strategy="stratified_random", time_column=None
    )
    rows = pd.concat([temporal_sample_training_df] * 8, ignore_index=True)
    config = TrainingConfig(
        model=ModelConfig(
            "lgbm",
            {"n_estimators": 3, "verbosity": -1},
            EarlyStoppingConfig(enabled=enabled, stopping_rounds=3),
        )
    )
    config.calibration.n_splits = 2
    result = train_model(
        use_case=use_case,
        config=config,
        fit_df=rows.iloc[:60],
        validation_df=rows.iloc[60:70],
        test_df=rows.iloc[70:],
        calibration_method=method,
    )
    experiment_id = tracking.setup_local_experiment(
        experiment_name="lightgbm-classifier",
        tracking_uri=local_mlflow_uri,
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
    X = rows.iloc[70:].loc[:, list(use_case.feature_columns)]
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
    local_mlflow_uri: str,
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
    tracking_uri = local_mlflow_uri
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
        )
        if write_manifest:
            tracker.stage_manifest(text="{}", path=manifest_path)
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
    local_mlflow_uri: str,
) -> None:
    tracking_uri = local_mlflow_uri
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
    tmp_path: Path, local_mlflow_uri: str
) -> None:
    tracking_uri = local_mlflow_uri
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
    local_mlflow_uri: str,
) -> None:
    tracking_uri = local_mlflow_uri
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
    local_mlflow_uri: str,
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
        tracking_uri=local_mlflow_uri,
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
    client = MlflowClient(tracking_uri=local_mlflow_uri)
    artifacts = client.list_artifacts(run_id=run.info.run_id, path="shap")
    assert len(artifacts) == 3
    assert all(artifact.path.endswith(".png") for artifact in artifacts)
    assert client.get_run(run.info.run_id).data.tags["shap_status"] == "complete"
    assert client.list_artifacts(run.info.run_id, "feature_selection")[0].path.endswith(
        "importances.json"
    )


@pytest.mark.integration
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_logged_calibrated_model_can_be_reloaded(
    binary_use_case: UseCase,
    method: str,
    tmp_path: Path,
    sample_config_yaml: Path,
    sample_training_df: pd.DataFrame,
    config_factory: Callable[..., TrainingConfig],
    local_mlflow_uri: str,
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
        tracking_uri=local_mlflow_uri,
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

    client = MlflowClient(tracking_uri=local_mlflow_uri)
    logged_run = client.get_run(model_info.run_id)
    probabilities = reloaded_model.predict_proba(
        test_df.loc[:, list(use_case.feature_columns)]
    )

    assert probabilities.shape == (len(test_df), 2)
    assert logged_run.data.tags["threshold_selection"] == "validation split"
