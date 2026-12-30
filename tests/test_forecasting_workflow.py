"""Offline forecasting training and batch prediction integration."""

import logging
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import mlflow
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from mlkit.data.storage import write_parquet_dataset
from mlkit.forecasting.config import ForecastConfig
from mlkit.forecasting.jobs import batch as forecast_batch
from mlkit.forecasting.jobs import training as forecast_training
from mlkit.forecasting.jobs.batch import predict_forecasting_job
from mlkit.forecasting.jobs.training import train_forecasting_job
from mlkit.forecasting.model_loader import load_forecast_model
from mlkit.tracking.manifest import ForecastingManifest
from mlkit.use_cases import ForecastingUseCase


@pytest.mark.unit
def test_job_imports_keep_forecast_training_out_of_tabular_and_batch_jobs() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import mlkit.batch_predict\n"
                "import mlkit.train\n"
                "assert 'mlkit.forecasting.jobs.batch' not in sys.modules\n"
                "assert 'mlkit.forecasting.model_loader' not in sys.modules\n"
                "import mlkit.forecasting.jobs.batch\n"
                "assert 'mlkit.forecasting.jobs.training' not in sys.modules\n"
                "assert 'mlkit.forecasting.tracking' not in sys.modules\n"
            ),
        ],
        check=True,
    )


@pytest.mark.unit
def test_forecast_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ForecastConfig.model_validate(
            {
                "use_case": "sample",
                "model": {"model_alias": "linreg"},
                "forecast": {"min_history": 12, "season_length": 6, "features": {}},
                "unknown": True,
            }
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "alias"),
    [("../sample", "linreg"), (r"..\sample", "linreg"), ("sample", "a/b")],
)
def test_default_forecast_manifest_rejects_path_separators(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    name: str,
    alias: str,
) -> None:
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        forecast_training,
        "get_forecasting_use_case",
        lambda name: replace(forecast_case, name=name),
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": name,
                "model": {"model_alias": alias},
                "forecast": {
                    "min_history": 12,
                    "season_length": 6,
                    "features": {"lags": [1]},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="path separators"):
        train_forecasting_job(config_path=config, dataset_name="history")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("seeds", "overrides", "expected"),
    [
        ({}, {}, (42, 42)),
        ({"training": 11, "model": 12}, {"random_state": 13}, (11, 12)),
        (
            {"training": 11, "model": 12},
            {
                "random_state": 13,
                "training_random_state": "inherit",
                "model_random_state": "inherit",
            },
            (13, 13),
        ),
        ({"model": 12}, {"training_random_state": 0}, (0, 12)),
    ],
)
def test_forecast_job_seed_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    seeds: dict,
    overrides: dict,
    expected: tuple[int, int],
) -> None:
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(
        forecast_training, "get_forecasting_use_case", lambda name: forecast_case
    )
    monkeypatch.setattr(
        forecast_training, "read_forecast_history", lambda **kwargs: history_df
    )
    monkeypatch.setattr(forecast_training, "log_forecast", lambda **kwargs: None)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": "sample",
                "seeds": seeds,
                "model": {"model_alias": "linreg"},
                "forecast": {
                    "min_history": 12,
                    "season_length": 6,
                    "features": {"lags": [1]},
                },
            }
        ),
        encoding="utf-8",
    )
    result = train_forecasting_job(
        config_path=config,
        dataset_name="history",
        manifest_path=tmp_path / "manifest.json",
        **overrides,
    )
    assert (result.training_seed, result.model_seed) == expected


@pytest.mark.integration
def test_forecast_job_passes_lightgbm_stopping_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(
        forecast_training, "get_forecasting_use_case", lambda name: forecast_case
    )
    monkeypatch.setattr(
        forecast_training, "read_forecast_history", lambda **kwargs: history_df
    )
    monkeypatch.setattr(forecast_training, "log_forecast", lambda **kwargs: None)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": "sample",
                "model": {
                    "model_alias": "lgbm",
                    "model_params": {"n_estimators": 3, "verbosity": -1},
                    "early_stopping": {"eval_every": 2, "early_stopping_evals": 3},
                },
                "forecast": {
                    "min_history": 2,
                    "season_length": 6,
                    "features": {"lags": [1]},
                },
                "tuning": {"enabled": True, "n_trials": 1, "n_splits": 2},
            }
        ),
        encoding="utf-8",
    )
    result = train_forecasting_job(
        config_path=config,
        dataset_name="history",
        manifest_path=tmp_path / "manifest.json",
    )
    assert result.tuning is not None
    assert result.tuning.early_stopping is not None
    assert result.tuning.early_stopping["eval_every"] == 2
    assert result.tuning.early_stopping["early_stopping_evals"] == 3
    assert result.tuning.best_params["n_estimators"] in (2, 3)


@pytest.mark.integration
@pytest.mark.parametrize("failure_stage", ["read", "metrics"])
def test_forecast_job_logs_failure_and_preserves_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
    failure_stage: str,
) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(
        forecast_training, "get_forecasting_use_case", lambda name: forecast_case
    )
    failure = ValueError("history unavailable")

    def read_history(**kwargs: object) -> pd.DataFrame:
        if failure_stage == "read":
            raise failure
        return history_df

    monkeypatch.setattr(forecast_training, "read_forecast_history", read_history)
    monkeypatch.setattr(forecast_training, "log_forecast", lambda **kwargs: None)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": "sample",
                "model": {"model_alias": "linreg"},
                "forecast": {
                    "min_history": 12,
                    "season_length": 6,
                    "features": {"lags": [1]},
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError if failure_stage == "read" else IsADirectoryError
    ) as exc:
        train_forecasting_job(
            config_path=config,
            dataset_name="history",
            manifest_path=tmp_path / "manifest.json",
            metrics_path=tmp_path,
        )

    if failure_stage == "read":
        assert exc.value is failure
    assert "Forecast training job failed for config" in caplog.text
    assert "Forecast training job completed" not in caplog.text
    assert "Forecast metrics written" not in caplog.text
    assert caplog.handler in logging.getLogger().handlers


@pytest.mark.integration
def test_tuned_forecast_job_tracks_and_loads_final_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(
        forecast_training, "get_forecasting_use_case", lambda name: forecast_case
    )
    monkeypatch.setattr(
        "mlkit.forecasting.tracking._log_forecast_shap", lambda *args: None
    )
    monkeypatch.setattr(
        "mlkit.forecasting.tracking._log_forecast_figures", lambda *args: None
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": "sample",
                "random_state": 10,
                "seeds": {"training": 11, "model": 12},
                "model": {"model_alias": "ridge", "model_params": {"alpha": 999}},
                "tuning": {"enabled": True, "n_trials": 1, "n_splits": 2},
                "forecast": {
                    "min_history": 12,
                    "season_length": 6,
                    "features": {"lags": [1, 6]},
                },
            }
        ),
        encoding="utf-8",
    )
    write_parquet_dataset(
        df=history_df,
        dataset_name="history",
        timestamp_column="time",
        overwrite_partitions=True,
    )
    manifest_path = tmp_path / "data" / "manifests" / "sample-ridge-forecast.json"
    result = train_forecasting_job(
        config_path=config,
        dataset_name="history",
        random_state=13,
        training_random_state="inherit",
        model_random_state=0,
    )
    assert result.tuning is not None
    assert (result.training_seed, result.model_seed) == (13, 0)
    manifest = ForecastingManifest.read(manifest_path)
    logged_manifest = mlflow.MlflowClient().download_artifacts(
        manifest.run.run_id, f"manifest/{manifest_path.name}"
    )
    assert Path(logged_manifest).read_bytes() == manifest_path.read_bytes()
    recorded = mlflow.artifacts.load_dict(
        f"runs:/{manifest.run.run_id}/forecast/tuning.json"
    )
    assert recorded == asdict(result.tuning)
    assert recorded["best_params"]["alpha"] == result.model_config["alpha"]
    assert (recorded["random_state"], recorded["model_random_state"]) == (13, 0)
    params = mlflow.MlflowClient().get_run(manifest.run.run_id).data.params
    assert params["training_random_state"] == "13"
    assert params["model_random_state"] == "0"
    assert "val_prediction_mae" in result.metrics
    assert (
        not load_forecast_model(use_case=forecast_case, manifest=manifest)
        .predict(history_df)
        .empty
    )


@pytest.mark.integration
def test_forecast_training_and_batch_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    minimum = 12
    window = 4
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(
        forecast_training, "get_forecasting_use_case", lambda name: forecast_case
    )
    monkeypatch.setattr(
        forecast_batch, "get_forecasting_use_case", lambda name: forecast_case
    )

    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": "sample",
                "model": {"model_alias": "linreg"},
                "forecast": {
                    "min_history": minimum,
                    "season_length": 6,
                    "features": {
                        "lags": [1, 6, 12],
                        "date_features": ["hour"],
                        "lag_transforms": {
                            "RollingMean": [
                                {"lags": [1], "params": {"window_size": window}}
                            ]
                        },
                        "target_transforms": [{"name": "LocalStandardScaler"}],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    dataset = "history"
    write_parquet_dataset(
        df=history_df,
        dataset_name=dataset,
        timestamp_column="time",
        overwrite_partitions=True,
    )
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "predictions" / "forecast.parquet"
    metrics_path = tmp_path / "metrics.json"

    result = train_forecasting_job(
        config_path=config,
        dataset_name=dataset,
        manifest_path=manifest_path,
        metrics_path=metrics_path,
    )

    manifest = ForecastingManifest.read(manifest_path)
    assert pd.Timestamp(manifest.training.cutoff) == result.cutoff
    assert result.cutoff == history_df["time"].max()
    assert manifest.training.min_history == minimum
    assert yaml.safe_load(metrics_path.read_text()) == result.metrics
    messages = [
        "Loaded forecast configuration",
        f"Loaded {len(history_df)} forecast history rows.",
        "Validated forecast history:",
        "Rolling forecast cross-validation completed",
        "Aggregate forecast and seasonal-naive baseline metrics:",
        "Final forecast fit completed",
        f"Forecast logged to MLflow and manifest published to '{manifest_path}'.",
        f"Forecast metrics written to '{metrics_path}'.",
        "Forecast training job completed",
    ]
    positions = [caplog.text.index(message) for message in messages]
    assert positions == sorted(positions)
    assert caplog.handler in logging.getLogger().handlers

    other_config = yaml.safe_load(config.read_text())
    other_config["forecast"]["min_history"] = 15
    other_config["forecast"]["features"]["lag_transforms"]["RollingMean"][0]["params"][
        "window_size"
    ] = 6
    config.write_text(yaml.safe_dump(other_config), encoding="utf-8")
    other_manifest_path = tmp_path / "other-manifest.json"
    other_result = train_forecasting_job(
        config_path=config,
        dataset_name=dataset,
        manifest_path=other_manifest_path,
    )
    other_manifest = ForecastingManifest.read(other_manifest_path)
    assert other_manifest.training.min_history == 15
    assert result.feature_config != other_result.feature_config
    for snapshot, expected in (
        (manifest, result.feature_config),
        (other_manifest, other_result.feature_config),
    ):
        recorded = mlflow.artifacts.load_dict(
            f"runs:/{snapshot.run.run_id}/forecast/features.json"
        )
        assert recorded == expected
    provenance = mlflow.artifacts.load_dict(
        f"runs:/{manifest.run.run_id}/forecast/data_provenance.json"
    )
    assert provenance["fitted_cutoff"] == result.cutoff.isoformat()
    assert len(provenance["validation_origins"]) == 3
    client = mlflow.MlflowClient()
    assert (
        client.get_run(manifest.run.run_id).data.params["forecast_features_sha256"]
        != client.get_run(other_manifest.run.run_id).data.params[
            "forecast_features_sha256"
        ]
    )
    short_history = (
        history_df.loc[history_df["time"] <= result.cutoff]
        .groupby("zone")
        .tail(minimum)
    )
    assert (
        not load_forecast_model(use_case=forecast_case, manifest=manifest)
        .predict(short_history)
        .empty
    )
    with pytest.raises(ValueError, match="insufficient history"):
        load_forecast_model(
            use_case=forecast_case,
            manifest=other_manifest,
        ).predict(short_history)

    later = history_df.groupby("zone", sort=True).tail(6).copy()
    later["time"] += pd.Timedelta(minutes=60)
    later["target"] += 5000
    history_df = pd.concat([history_df, later], ignore_index=True).sort_values(
        ["zone", "time"]
    )
    write_parquet_dataset(
        df=history_df,
        dataset_name=dataset,
        timestamp_column="time",
        overwrite_partitions=True,
    )

    predict_forecasting_job(
        use_case_name="sample",
        dataset_name=dataset,
        manifest_path=manifest_path,
        output_path=output,
    )

    actual = pd.read_parquet(output)
    expected = load_forecast_model(use_case=forecast_case, manifest=manifest).predict(
        history_df
    )
    pd.testing.assert_frame_equal(actual, expected)
    assert actual["time"].min() == later["time"].max() + pd.Timedelta(minutes=10)
