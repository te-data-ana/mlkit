import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient

import mlkit
from mlkit import train
from mlkit.config import RuntimeSettings
from mlkit.config.schemas import TrainingConfig, TrainingSeedOverrides, TuningConfig
from mlkit.data.splitting import create_data_splits, load_split_metadata
from mlkit.serving.model_loader import LoadedModel, ModelMetadata, load_model
from mlkit.serving.predictor import Predictor
from mlkit.tracking import TrainingManifest
from mlkit.training import TuningResult
from mlkit.use_cases import UseCase

pytestmark = pytest.mark.usefixtures("synthetic_use_case_registry")

TEMPORAL_METADATA = {
    "strategy": "temporal",
    "fit_rows": 70,
    "validation_rows": 10,
    "test_rows": 10,
    "monitoring_rows": 10,
    "fit_fraction": 0.7,
    "validation_fraction": 0.1,
    "test_fraction": 0.1,
    "monitoring_fraction": 0.1,
    "fit_actual_fraction": 0.7,
    "validation_actual_fraction": 0.1,
    "test_actual_fraction": 0.1,
    "monitoring_actual_fraction": 0.1,
    "fit_start": "2026-01-01T00:00:00",
    "fit_end": "2026-01-10T00:00:00",
    "validation_start": "2026-01-11T00:00:00",
    "validation_end": "2026-01-31T00:00:00",
    "test_start": "2026-02-01T00:00:00",
    "test_end": "2026-02-02T00:00:00",
    "monitoring_start": "2026-02-03T00:00:00",
    "monitoring_end": "2026-02-04T00:00:00",
}


@pytest.mark.integration
def test_multiclass_registered_model_and_manifest_use_argmax(
    tmp_path: Path,
    sample_config_yaml: Path,
    multiclass_use_case: UseCase,
    multiclass_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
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
    result = train.run_training_job(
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


def write_temporal_metadata(directory: Path, name: str = "temporal") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(
        json.dumps(TEMPORAL_METADATA), encoding="utf-8"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("registration_args", "expected_registration"),
    [
        (["--register-model"], True),
        (["--register-model", "false"], False),
        (["--no-register-model"], False),
    ],
)
def test_training_cli_passes_run_time_options(
    monkeypatch: pytest.MonkeyPatch,
    registration_args: list[str],
    expected_registration: bool,
) -> None:
    training_job = MagicMock(
        return_value=SimpleNamespace(
            model_config={"model_name": "LogisticRegression"},
            metrics={"roc_auc": 0.8},
        )
    )
    monkeypatch.setattr(train, "run_training_job", training_job)

    mlkit.main(
        [
            "train",
            "--config",
            "lr.yaml",
            "--calibration_method",
            "isotonic",
            "--n_jobs",
            "2",
            "--tune-model",
            "--select-features",
            *registration_args,
        ]
    )

    assert training_job.call_args.kwargs["register_model"] is expected_registration
    assert training_job.call_args.kwargs["calibration_method"] == "isotonic"
    assert training_job.call_args.kwargs["n_jobs"] == 2
    assert training_job.call_args.kwargs["tune_model"] is True
    assert training_job.call_args.kwargs["select_features"] is True


@pytest.mark.unit
def test_training_cli_requires_config(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="2"):
        mlkit.main(["train"])

    assert "--config" in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"calibration_method": "temperature"}, ValueError, "calibration.method"),
        ({"n_jobs": 0}, ValueError, "n_jobs"),
        ({"register_model": "true"}, TypeError, "boolean"),
        ({"tune_model": "true"}, TypeError, "boolean"),
        ({"select_features": "true"}, TypeError, "boolean"),
    ],
)
def test_run_training_job_rejects_invalid_run_time_options(
    monkeypatch: pytest.MonkeyPatch,
    sample_config_yaml: Path,
    options: dict[str, bool | int | str],
    error: type[Exception],
    message: str,
) -> None:
    monkeypatch.setattr(train, "configure_logging", MagicMock())

    with pytest.raises(error, match=message):
        train.run_training_job(
            config_file=sample_config_yaml,
            **options,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("validation", "selection", "message"),
    [
        (pd.DataFrame(), False, "nonempty validation"),
        (pd.DataFrame({"label": [0, 0]}), True, "every target class"),
    ],
)
def test_training_requires_valid_selection_and_shap_holdout(
    validation: pd.DataFrame,
    selection: bool,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    write_temporal_metadata(tmp_path / "splits")
    config = config_factory()
    monkeypatch.setattr(train, "configure_logging", MagicMock())
    monkeypatch.setattr(train, "load_config", lambda **_: (config, tmp_path / "c.yaml"))
    monkeypatch.setattr(
        train,
        "load_and_validate_training_splits",
        lambda **_: (pd.DataFrame(), validation, pd.DataFrame()),
    )
    with pytest.raises(ValueError, match=message):
        train.run_training_job(
            "c.yaml",
            select_features=selection,
            settings=SimpleNamespace(
                data_dir=tmp_path,
                artifact_dir=tmp_path,
                mlflow_tracking_uri="sqlite:///unused",
            ),
        )


@pytest.mark.unit
def test_run_training_job_resolves_required_use_case_before_training(
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    tmp_path: Path,
) -> None:
    config = replace(config_factory(model_alias="lr"), use_case="alternate")
    settings = SimpleNamespace(
        config_dir=tmp_path,
        data_dir=tmp_path,
        artifact_dir=tmp_path / "artifacts",
        mlflow_tracking_uri="sqlite:///tracking.db",
        mlflow_experiment_name="test",
    )
    registry_lookup = MagicMock(side_effect=ValueError("stop after use_case lookup"))
    monkeypatch.setattr(train, "configure_logging", MagicMock())
    monkeypatch.setattr(train, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(
        train,
        "load_config",
        lambda **_: (config, tmp_path / "config.yaml"),
    )
    monkeypatch.setattr(train, "get_use_case", registry_lookup)

    with pytest.raises(ValueError, match="stop after use_case lookup"):
        train.run_training_job(
            config_file="lr.yaml",
        )

    registry_lookup.assert_called_once_with("alternate")


@pytest.mark.unit
def test_run_training_job_derives_experiment_from_use_case_and_split(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    caplog.set_level(logging.INFO)
    write_temporal_metadata(tmp_path / "splits")
    settings = SimpleNamespace(
        config_dir=Path("config"),
        data_dir=tmp_path,
        artifact_dir=Path("artifacts"),
        mlflow_tracking_uri="sqlite:///tracking.db",
    )
    config = config_factory()
    use_case = binary_use_case.name
    config_file = "train.yaml"
    split_name = "temporal"
    fit_df, validation_df = MagicMock(), MagicMock()
    validation_df.empty = False
    load_splits = MagicMock(return_value=(fit_df, validation_df, MagicMock()))
    training_result = MagicMock()
    training_result.metrics = {
        "roc_auc": 0.8,
        "pr_auc": 0.8,
        "f1": 0.8,
        "brier_score": 0.2,
        "calibration_error": 0.1,
    }
    train_model_mock = MagicMock(return_value=training_result)
    tracker = MagicMock(run_id="run-id")
    run = MagicMock()
    run.return_value.__enter__.return_value = tracker

    monkeypatch.setattr(train, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(train, "configure_logging", lambda: None)
    monkeypatch.setattr(train, "load_config", lambda **_: (config, Path(config_file)))
    monkeypatch.setattr(train, "load_and_validate_training_splits", load_splits)
    monkeypatch.setattr(train, "train_model", train_model_mock)
    monkeypatch.setattr(train, "log_shap_plots", MagicMock())
    monkeypatch.setattr(train, "training_run", run)
    monkeypatch.setattr(train, "log_experiment_result", MagicMock())

    train.run_training_job(
        config_file=config_file,
        register_model=False,
        write_manifest=False,
    )

    assert run.call_args.kwargs["experiment_name"] == f"{use_case}-{split_name}"
    tracker.log_documentation.assert_called_once()
    load_splits.assert_called_once_with(
        split_name=split_name,
        split_dir=tmp_path / "splits",
        use_case=binary_use_case,
        metadata=load_split_metadata(tmp_path / "splits/temporal.json"),
    )
    train_model_mock.assert_called_once_with(
        config=config,
        fit_df=fit_df,
        validation_df=validation_df,
        test_df=load_splits.return_value[2],
        use_case=binary_use_case,
        calibration_method="none",
        n_jobs=1,
        model_params_override=None,
    )
    log_messages = [
        "Loaded training configuration",
        "Loaded validated split",
        "Hyperparameter tuning is disabled",
        "Training results logged to MLflow",
        "Model registration is disabled; skipping registry and promotion steps",
        "Training job completed",
    ]
    log_positions = [caplog.text.index(message) for message in log_messages]
    assert log_positions == sorted(log_positions)


@pytest.mark.unit
def test_run_training_job_uses_run_time_options_and_writes_unregistered_manifest(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    use_case = binary_use_case.name
    write_temporal_metadata(tmp_path / "splits")
    settings = SimpleNamespace(
        config_dir=tmp_path,
        data_dir=tmp_path,
        artifact_dir=tmp_path / "artifacts",
        mlflow_tracking_uri="sqlite:///tracking.db",
        mlflow_experiment_name="experiment",
    )
    config = replace(
        config_factory(),
        register_model=True,
        seed_overrides=TrainingSeedOverrides(training=41, model=42),
    )
    training_result = SimpleNamespace(
        trained_pipeline=MagicMock(),
        metrics={
            "roc_auc": 0.84,
            "pr_auc": 0.82,
            "f1": 0.75,
            "brier_score": 0.18,
            "calibration_error": 0.09,
        },
        model_config={"model_name": "LogisticRegression"},
        feature_names_in=["feature"],
        feature_names_out=["feature"],
        threshold_data="validation split",
        threshold=0.42,
    )
    train_model_mock = MagicMock(return_value=training_result)
    model_info = SimpleNamespace(
        model_uri="runs:/run-123/model",
        model_uuid="model-123",
        artifact_path="model",
        mlflow_version="3.16.0",
    )
    tracker = MagicMock(run_id="run-123")
    run = MagicMock()
    run.return_value.__enter__.return_value = tracker
    monkeypatch.setattr(train, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(
        train,
        "load_config",
        lambda **_: (config, tmp_path / "lr.yaml"),
    )
    monkeypatch.setattr(
        train,
        "load_and_validate_training_splits",
        MagicMock(
            return_value=(pd.DataFrame(), pd.DataFrame({"value": [1]}), pd.DataFrame())
        ),
    )
    monkeypatch.setattr(train, "log_shap_plots", MagicMock())
    monkeypatch.setattr(train, "train_model", train_model_mock)
    monkeypatch.setattr(train, "training_run", run)
    monkeypatch.setattr(
        train,
        "log_experiment_result",
        MagicMock(return_value=model_info),
    )
    model_registry = MagicMock()
    monkeypatch.setattr(train, "ModelRegistry", model_registry)

    config_file = "lr.yaml"
    split_name = "temporal"
    classifier_alias = config.model.model_alias
    run_name = f"{use_case}-{classifier_alias}-{split_name}"

    train.run_training_job(
        config_file=config_file,
        register_model=False,
        calibration_method="isotonic",
        n_jobs=3,
        random_state=19,
        training_random_state="inherit",
    )

    assert train_model_mock.call_args.kwargs["calibration_method"] == "isotonic"
    assert train_model_mock.call_args.kwargs["n_jobs"] == 3
    effective = train_model_mock.call_args.kwargs["config"]
    assert (effective.training_seed, effective.model_seed) == (19, 42)
    assert config.calibration.n_splits == 3
    expected_split_metadata = {
        f"split_{key}": value for key, value in TEMPORAL_METADATA.items()
    }
    assert (
        tracker.log_context.call_args.kwargs["split_metadata"]
        == expected_split_metadata
    )
    documentation = tracker.log_documentation.call_args.kwargs
    assert documentation["config"] == effective
    assert documentation["model_version"] is None
    assert documentation["model_info"] is model_info
    manifest = tracker.stage_manifest.call_args.kwargs
    assert manifest["path"] == tmp_path / f"manifests/{run_name}.json"
    model_registry.assert_not_called()


@pytest.mark.unit
def test_run_training_job_logs_tuning_result_and_fits_final_model(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    write_temporal_metadata(tmp_path / "splits")
    config = replace(
        config_factory(model_alias="rf"),
        random_state=19,
        tuning=TuningConfig(
            n_trials=3,
            n_splits=2,
            metric="roc_auc",
        ),
    )
    config_file = "train.yaml"
    split_name = "temporal"
    settings = SimpleNamespace(
        config_dir=Path("config"),
        data_dir=tmp_path,
        artifact_dir=Path("artifacts"),
        mlflow_tracking_uri="sqlite:///tracking.db",
        mlflow_experiment_name="experiment",
    )
    train_df = pd.DataFrame(
        {
            "reference_date": pd.date_range("2026-01-01", periods=10),
            "label": [0, 1] * 5,
            "feature": range(10),
        }
    )
    test_df = pd.DataFrame({"label": [0, 1], "feature": [10, 11]})
    fit_df, validation_df = train_df.iloc[:8], train_df.iloc[8:]
    load_splits = MagicMock(return_value=(fit_df, validation_df, test_df))
    optimizer = MagicMock(
        return_value=TuningResult(
            best_params={"n_estimators": 150, "max_depth": None},
            best_score=0.83,
            metric="roc_auc",
            n_trials=3,
            n_splits=2,
            time_column="reference_date",
        )
    )
    final_training = MagicMock()
    final_training.metrics = {
        "roc_auc": 0.8,
        "pr_auc": 0.8,
        "f1": 0.8,
        "brier_score": 0.2,
        "calibration_error": 0.1,
    }
    train_model = MagicMock(return_value=final_training)
    tracker = MagicMock(run_id="run-id")
    run = MagicMock()
    run.return_value.__enter__.return_value = tracker
    log_experiment_result = MagicMock()

    monkeypatch.setattr(train, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(train, "load_config", lambda **_: (config, Path(config_file)))
    monkeypatch.setattr(train, "load_and_validate_training_splits", load_splits)
    monkeypatch.setattr(train, "optimize_hyperparameters", optimizer)
    monkeypatch.setattr(train, "train_model", train_model)
    monkeypatch.setattr(train, "log_shap_plots", MagicMock())
    monkeypatch.setattr(train, "training_run", run)
    monkeypatch.setattr(train, "log_experiment_result", log_experiment_result)

    result = train.run_training_job(
        config_file=config_file,
        tune_model=True,
        register_model=False,
        write_manifest=False,
    )

    assert result is final_training
    load_splits.assert_called_once_with(
        split_name=split_name,
        split_dir=tmp_path / "splits",
        use_case=binary_use_case,
        metadata=load_split_metadata(tmp_path / "splits/temporal.json"),
    )
    assert optimizer.call_count == 1
    assert optimizer.call_args.kwargs["config"].tuning.enabled is True
    fit_df = optimizer.call_args.kwargs["train_df"]
    validation_df = train_model.call_args.kwargs["validation_df"]
    assert set(fit_df.index).isdisjoint(validation_df.index)
    assert len(fit_df) + len(validation_df) == len(train_df)
    assert optimizer.call_args.kwargs["use_case"] is binary_use_case
    assert optimizer.call_args.kwargs["n_jobs"] == 1
    assert log_experiment_result.call_args.kwargs["config"].tuning.enabled is True
    train_model.assert_called_once_with(
        config=optimizer.call_args.kwargs["config"],
        fit_df=fit_df,
        validation_df=validation_df,
        test_df=test_df,
        use_case=binary_use_case,
        model_params_override={"n_estimators": 150, "max_depth": None},
        calibration_method="none",
        n_jobs=1,
    )
    tracker.log_tuning.assert_called_once_with(result=optimizer.return_value, n_jobs=1)
    tracker.stage_manifest.assert_not_called()


@pytest.mark.unit
def test_tuning_excludes_threshold_validation(
    binary_use_case: UseCase,
    random_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    tmp_path: Path,
) -> None:
    config = replace(
        config_factory(model_alias="dt"),
        use_case="binary_uc",
        split_name="s",
        random_state=17,
        tuning=TuningConfig(n_trials=2, n_splits=2),
    )
    train_df = pd.DataFrame({"label": [0, 1] * 25})
    fit_df, validation_df = train_df.iloc[:40], train_df.iloc[40:]
    test_df = pd.DataFrame({"label": [0, 1]}, index=[50, 51])
    create_data_splits(
        use_case=random_use_case,
        df=pd.DataFrame({"label": [0, 1] * 50}),
        split_name="s",
        random_state=7,
        settings=SimpleNamespace(data_dir=tmp_path),
    )
    settings = SimpleNamespace(
        config_dir=tmp_path,
        data_dir=tmp_path,
        artifact_dir=tmp_path,
        mlflow_tracking_uri="sqlite:///unused",
    )
    optimizer = MagicMock(
        return_value=TuningResult(
            best_params={},
            best_score=0.8,
            metric="roc_auc",
            n_trials=2,
            n_splits=2,
            time_column="reference_date",
        )
    )
    model = MagicMock()
    model.metrics = {
        "roc_auc": 0.8,
        "pr_auc": 0.8,
        "f1": 0.8,
        "brier_score": 0.2,
        "calibration_error": 0.1,
    }
    monkeypatch.setattr(train, "load_config", lambda **_: (config, tmp_path / "c.yaml"))
    monkeypatch.setattr(
        train,
        "get_use_case",
        lambda _: random_use_case,
    )
    monkeypatch.setattr(
        train,
        "load_and_validate_training_splits",
        lambda **_: (fit_df, validation_df, test_df),
    )
    monkeypatch.setattr(train, "optimize_hyperparameters", optimizer)
    monkeypatch.setattr(train, "train_model", MagicMock(return_value=model))
    monkeypatch.setattr(train, "log_shap_plots", MagicMock())
    tracker = MagicMock(run_id="r")
    run = MagicMock()
    run.return_value.__enter__.return_value = tracker
    monkeypatch.setattr(train, "training_run", run)
    monkeypatch.setattr(train, "log_experiment_result", MagicMock())

    train.run_training_job(
        config_file="c.yaml",
        tune_model=True,
        write_manifest=False,
        settings=settings,
    )
    tuned = optimizer.call_args.kwargs["train_df"]
    assert set(tuned.index) == set(fit_df.index)
    assert train.train_model.call_args.kwargs["fit_df"].equals(tuned)
    assert train.train_model.call_args.kwargs["validation_df"].equals(validation_df)
    assert set(tuned.index).isdisjoint(validation_df.index)
    split_params = tracker.log_context.call_args.kwargs["split_metadata"]
    assert split_params == {
        f"split_{key}": value
        for key, value in load_split_metadata(tmp_path / "splits/s.json")
        .model_dump(exclude_none=True)
        .items()
    }


@pytest.mark.unit
def test_training_requires_split_metadata_before_experiment_setup(
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    tmp_path: Path,
) -> None:
    config = replace(config_factory(), split_name="missing")
    monkeypatch.setattr(train, "load_config", lambda **_: (config, tmp_path / "c.yaml"))
    setup = MagicMock()
    monkeypatch.setattr(train, "training_run", setup)
    with pytest.raises(FileNotFoundError, match="missing.json"):
        train.run_training_job(
            config_file="c.yaml",
            split_dir=tmp_path,
        )
    setup.assert_not_called()


@pytest.mark.unit
def test_training_rejects_split_strategy_mismatch(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    tmp_path: Path,
) -> None:
    create_data_splits(
        use_case=replace(
            binary_use_case, time_column=None, split_strategy="stratified_random"
        ),
        df=pd.DataFrame({"label": [0, 1] * 50}),
        split_name="s",
        settings=SimpleNamespace(data_dir=tmp_path),
    )
    config = replace(config_factory(), split_name="s")
    monkeypatch.setattr(train, "load_config", lambda **_: (config, tmp_path / "c.yaml"))
    with pytest.raises(ValueError, match="requires 'temporal'"):
        train.run_training_job(
            config_file="c.yaml",
            split_dir=tmp_path / "splits",
        )


@pytest.mark.unit
@pytest.mark.parametrize("promote_model", [False, True])
@pytest.mark.parametrize("champion_present", [False, True])
def test_registration_uses_derived_name_and_only_promotion_aliases(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    promote_model: bool,
    champion_present: bool,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    use_case = binary_use_case.name
    write_temporal_metadata(tmp_path / "splits")
    config = replace(config_factory(model_alias="rf"), register_model=True)
    settings = SimpleNamespace(
        config_dir=tmp_path,
        data_dir=tmp_path,
        artifact_dir=tmp_path / "artifacts",
        mlflow_tracking_uri="sqlite:///tracking.db",
        mlflow_experiment_name="experiment",
    )
    training_result = SimpleNamespace(
        trained_pipeline=MagicMock(),
        metrics={
            "roc_auc": 0.84,
            "pr_auc": 0.82,
            "f1": 0.75,
            "brier_score": 0.18,
            "calibration_error": 0.09,
        },
        model_config={"model_name": "churn-risk"},
        feature_names_in=["feature_in_1", "feature_in_2"],
        feature_names_out=["feature_out_1", "feature_out_2"],
        threshold_data="validation split",
        threshold=0.42,
    )
    registered_version = SimpleNamespace(version=7, run_id="training-run")
    model_info = SimpleNamespace(
        model_uri="runs:/training-run/model",
        model_uuid="model-456",
        artifact_path="model",
        mlflow_version="3.16.0",
    )
    registry = MagicMock()
    registry.register_model.return_value = registered_version
    registry.get_champion_version.return_value = (
        SimpleNamespace(version="2", run_id="champion-run")
        if champion_present
        else None
    )
    registry.get_comparable_metrics.return_value = {
        "roc_auc": 0.5,
        "pr_auc": 0.5,
        "f1": 0.5,
        "brier_score": 0.5,
        "calibration_error": 0.5,
    }
    tracker = MagicMock(run_id="training-run")
    tracker.log_documentation.return_value = "# Model Card"
    run = MagicMock()
    run.return_value.__enter__.return_value = tracker

    config_file = "train.yaml"
    split_name = "temporal"
    classifier_alias = config.model.model_alias
    run_name = f"{use_case}-{classifier_alias}-{split_name}"
    model_name = f"{use_case}-model"

    monkeypatch.setattr(train, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(
        train, "load_config", lambda **_: (config, tmp_path / config_file)
    )
    monkeypatch.setattr(
        train,
        "load_and_validate_training_splits",
        MagicMock(
            return_value=(pd.DataFrame(), pd.DataFrame({"value": [1]}), pd.DataFrame())
        ),
    )
    monkeypatch.setattr(train, "log_shap_plots", MagicMock())
    monkeypatch.setattr(train, "train_model", MagicMock(return_value=training_result))
    monkeypatch.setattr(train, "training_run", run)
    monkeypatch.setattr(
        train,
        "log_experiment_result",
        MagicMock(return_value=model_info),
    )
    monkeypatch.setattr(train, "ModelRegistry", lambda: registry)

    result = train.run_training_job(
        config_file=config_file,
        promote_model=promote_model,
        write_manifest=True,
    )

    assert result is training_result
    run.assert_called_once_with(
        experiment_name=f"{use_case}-{split_name}",
        run_name=run_name,
        tracking_uri="sqlite:///tracking.db",
        artifact_dir=tmp_path / "artifacts",
    )
    registry.register_model.assert_called_once_with(
        model_info=model_info,
        model_name=model_name,
    )
    if promote_model:
        registry.set_alias.assert_any_call(
            model_name=model_name,
            model_alias="champion",
            model_version=7,
        )
        if champion_present:
            registry.get_comparable_metrics.assert_called_once()
            assert (
                registry.get_comparable_metrics.call_args.kwargs["run_id"]
                == "champion-run"
            )
            registry.set_alias.assert_any_call(
                model_name=model_name, model_alias="former_champion", model_version="2"
            )
        else:
            registry.get_comparable_metrics.assert_not_called()
            registry.get_champion_version.assert_called_once_with(model_name=model_name)
    else:
        registry.set_alias.assert_not_called()
        registry.get_champion_version.assert_not_called()
    documentation = tracker.log_documentation.call_args.kwargs
    assert documentation["model_name"] == model_name
    assert documentation["model_version"] == 7
    registry.update_model_description.assert_called_once_with(
        model_name=model_name, model_version=7, description="# Model Card"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "case_fixture", ["binary_use_case", "multiclass_use_case", "regression_use_case"]
)
def test_training_compares_existing_champion_for_every_task(
    request: pytest.FixtureRequest,
    case_fixture: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    use_case: UseCase = request.getfixturevalue(case_fixture)
    use_case = replace(
        use_case, split_strategy="temporal", time_column="reference_date"
    )
    write_temporal_metadata(tmp_path / "splits")
    config = replace(config_factory(), register_model=True)
    if use_case.task == "regression":
        config = replace(
            config,
            promotion=replace(config.promotion, metric_weights={"mae": 1.0}),
        )
    tracker = MagicMock(run_id="candidate-run")
    run = MagicMock()
    run.return_value.__enter__.return_value = tracker
    registry = MagicMock()
    registry.register_model.return_value = SimpleNamespace(version="3")
    registry.get_champion_version.return_value = SimpleNamespace(
        version="2", run_id="champion-run"
    )
    candidate_metrics = (
        {"mae": 2.0}
        if use_case.task == "regression"
        else {
            "roc_auc": 0.8,
            "pr_auc": 0.8,
            "f1": 0.8,
            "brier_score": 0.2,
            "calibration_error": 0.1,
        }
    )
    registry.get_comparable_metrics.return_value = candidate_metrics.copy()
    result = MagicMock()
    result.metrics = candidate_metrics
    monkeypatch.setattr(train, "configure_logging", MagicMock())
    monkeypatch.setattr(train, "load_config", lambda **_: (config, tmp_path / "c.yaml"))
    monkeypatch.setattr(train, "get_use_case", lambda _: use_case)
    monkeypatch.setattr(
        train,
        "load_and_validate_training_splits",
        lambda **_: (pd.DataFrame(), pd.DataFrame({"value": [1]}), pd.DataFrame()),
    )
    monkeypatch.setattr(train, "training_run", run)
    monkeypatch.setattr(train, "train_model", MagicMock(return_value=result))
    monkeypatch.setattr(train, "log_shap_plots", MagicMock())
    monkeypatch.setattr(train, "log_experiment_result", MagicMock())
    monkeypatch.setattr(train, "ModelRegistry", lambda: registry)
    manifest = MagicMock()
    manifest.serialize.return_value = "{}"
    monkeypatch.setattr(train, "TrainingManifest", lambda **_: manifest)
    settings = SimpleNamespace(
        data_dir=tmp_path, artifact_dir=tmp_path, mlflow_tracking_uri="sqlite:///unused"
    )
    train.run_training_job("c.yaml", promote_model=True, settings=settings)
    kwargs = registry.get_comparable_metrics.call_args.kwargs
    assert kwargs["run_id"] == "champion-run"
    assert kwargs["expected_use_case"] == use_case
    assert kwargs["split_name"] == config.split_name
    assert kwargs["split_metadata"]
    registry.set_alias.assert_not_called()


@pytest.mark.unit
def test_incompatible_champion_does_not_change_alias(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_factory: Callable[..., TrainingConfig],
) -> None:
    write_temporal_metadata(tmp_path / "splits")
    config = replace(config_factory(), register_model=True)
    tracker = MagicMock(run_id="candidate-run")
    run = MagicMock()
    run.return_value.__enter__.return_value = tracker
    registry = MagicMock()
    registry.register_model.return_value = SimpleNamespace(version="3")
    registry.get_champion_version.return_value = SimpleNamespace(
        version="2", run_id="champion-run"
    )
    registry.get_comparable_metrics.side_effect = ValueError("metadata does not match")
    result = MagicMock()
    result.metrics = {
        "roc_auc": 0.8,
        "pr_auc": 0.8,
        "f1": 0.8,
        "brier_score": 0.2,
        "calibration_error": 0.1,
    }
    monkeypatch.setattr(train, "configure_logging", MagicMock())
    monkeypatch.setattr(train, "load_config", lambda **_: (config, tmp_path / "c.yaml"))
    monkeypatch.setattr(
        train,
        "load_and_validate_training_splits",
        lambda **_: (pd.DataFrame(), pd.DataFrame({"label": [0, 1]}), pd.DataFrame()),
    )
    monkeypatch.setattr(train, "training_run", run)
    monkeypatch.setattr(train, "train_model", MagicMock(return_value=result))
    monkeypatch.setattr(train, "log_shap_plots", MagicMock())
    monkeypatch.setattr(train, "log_experiment_result", MagicMock())
    monkeypatch.setattr(train, "ModelRegistry", lambda: registry)
    settings = SimpleNamespace(
        data_dir=tmp_path, artifact_dir=tmp_path, mlflow_tracking_uri="sqlite:///unused"
    )
    with pytest.raises(ValueError, match="metadata does not match"):
        train.run_training_job("c.yaml", promote_model=True, settings=settings)
    assert registry.get_comparable_metrics.call_args.kwargs["run_id"] == "champion-run"
    registry.set_alias.assert_not_called()


@pytest.mark.unit
def test_failure_after_promotion_reports_registry_side_effects(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_factory: Callable[..., TrainingConfig],
    caplog: pytest.LogCaptureFixture,
) -> None:
    write_temporal_metadata(tmp_path / "splits")
    config = replace(config_factory(), register_model=True)
    tracker = MagicMock(run_id="run")
    tracker.log_documentation.side_effect = RuntimeError("artifact failed")
    run = MagicMock()
    run.return_value.__enter__.return_value = tracker
    registry = MagicMock()
    registry.register_model.return_value = SimpleNamespace(version="3")
    registry.get_champion_version.return_value = None
    result = MagicMock()
    result.metrics = {
        "roc_auc": 0.8,
        "pr_auc": 0.8,
        "f1": 0.8,
        "brier_score": 0.2,
        "calibration_error": 0.1,
    }
    monkeypatch.setattr(train, "configure_logging", MagicMock())
    monkeypatch.setattr(train, "load_config", lambda **_: (config, tmp_path / "c.yaml"))
    monkeypatch.setattr(
        train,
        "load_and_validate_training_splits",
        lambda **_: (pd.DataFrame(), pd.DataFrame({"label": [0, 1]}), pd.DataFrame()),
    )
    monkeypatch.setattr(train, "training_run", run)
    monkeypatch.setattr(train, "train_model", MagicMock(return_value=result))
    monkeypatch.setattr(train, "log_shap_plots", MagicMock())
    monkeypatch.setattr(train, "log_experiment_result", MagicMock())
    monkeypatch.setattr(train, "ModelRegistry", lambda: registry)
    settings = SimpleNamespace(
        data_dir=tmp_path, artifact_dir=tmp_path, mlflow_tracking_uri="sqlite:///unused"
    )
    with pytest.raises(RuntimeError, match="artifact failed"):
        train.run_training_job("c.yaml", promote_model=True, settings=settings)
    registry.set_alias.assert_called_once_with(
        model_name=f"{binary_use_case.name}-model",
        model_alias="champion",
        model_version=3,
    )
    assert "Promotion attempted=True, completed=True" in caplog.text
