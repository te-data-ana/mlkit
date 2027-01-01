from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from mlkit import cli
from mlkit.data import storage
from mlkit.monitoring.core import build_monitoring_report
from mlkit.serving import batch as batch_predict
from mlkit.serving.model_loader import LoadedModel, ModelMetadata
from mlkit.serving.predictor import Predictor
from mlkit.tracking.manifest import TrainingManifest
from mlkit.use_cases import UseCase

pytestmark = [
    pytest.mark.usefixtures("isolated_cli_environment", "synthetic_use_case_registry"),
]


def test_batch_predict_cli_writes_opt_in_timestamp_to_unpartitioned_parquet(
    random_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class Model:
        classes_ = np.array([0, 1])

        def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
            return np.tile([0.3, 0.7], (len(df), 1))

    settings = SimpleNamespace(data_dir=tmp_path)
    source = pd.DataFrame({"label": [0, 1]})
    source.to_parquet(tmp_path / "input.parquet", index=False)
    prediction_time = datetime(2026, 2, 1, tzinfo=UTC)
    monkeypatch.setattr(cli, "ServingSettings", lambda: settings)
    monkeypatch.setattr(batch_predict, "validate_data", lambda df, use_case: df)
    monkeypatch.setattr(
        batch_predict,
        "load_model",
        lambda **kwargs: LoadedModel(
            Model(), ModelMetadata("model", None, 1, 0.5), random_use_case
        ),
    )
    monkeypatch.setattr(Predictor, "_timestamp", staticmethod(lambda: prediction_time))

    cli.main(
        [
            "batch-predict",
            "--use_case",
            "random_uc",
            "--input_dataset",
            "input.parquet",
            "--output_dataset",
            "batch_predictions/cohort",
            "--add_prediction_timestamp",
        ]
    )

    output = storage.read_parquet_dataset(
        "batch_predictions/cohort",
        timestamp_column="timestamp",
        settings=settings,
    )
    assert (tmp_path / "batch_predictions/cohort/data.parquet").is_file()
    assert output["timestamp"].tolist() == [prediction_time, prediction_time]
    assert output["label"].tolist() == [0, 1]
    reference = pd.concat([output.drop(columns="timestamp")] * 3, ignore_index=True)
    report = build_monitoring_report(
        reference,
        output,
        use_case=random_use_case,
        source_analysis="batch",
        drift=False,
    ).summary
    reference_rows = report[report["period"] == "reference"]
    analysis_rows = report[report["period"] == "analysis"]
    assert len(reference_rows) == 6
    assert reference_rows["timestamp"].isna().all()
    assert analysis_rows["timestamp"].tolist() == [pd.Timestamp("2026-02-01")]
    assert analysis_rows["source"].tolist() == ["batch"]


def test_batch_predict_cli_adds_missing_configured_time_column(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class Model:
        classes_ = np.array([0, 1])

        def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
            return np.tile([0.3, 0.7], (len(df), 1))

    settings = SimpleNamespace(data_dir=tmp_path)
    pd.DataFrame({"label": [0, 1]}).to_parquet(tmp_path / "input.parquet", index=False)
    prediction_time = datetime(2026, 2, 1, tzinfo=UTC)
    monkeypatch.setattr(cli, "ServingSettings", lambda: settings)
    monkeypatch.setattr(batch_predict, "validate_data", lambda df, use_case: df)
    monkeypatch.setattr(
        batch_predict,
        "load_model",
        lambda **kwargs: LoadedModel(
            Model(), ModelMetadata("model", None, 1, 0.5), binary_use_case
        ),
    )
    monkeypatch.setattr(Predictor, "_timestamp", staticmethod(lambda: prediction_time))

    cli.main(
        [
            "batch-predict",
            "--use_case",
            "binary_uc",
            "--input_dataset",
            "input.parquet",
            "--output_dataset",
            "batch_predictions/cohort",
            "--add_prediction_timestamp",
        ]
    )

    output = storage.read_parquet_dataset(
        "batch_predictions/cohort", timestamp_column="reference_date", settings=settings
    )
    assert output["reference_date"].tolist() == [prediction_time, prediction_time]
    assert (tmp_path / "batch_predictions/cohort/year=2026/month=2").is_dir()


def test_batch_predict_cli_scores_timestamp_free_parquet_with_manifest(
    random_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    training_manifest_factory: TrainingManifest,
) -> None:
    from mlkit import tracking

    settings = SimpleNamespace(data_dir=tmp_path, api_host="127.0.0.1", api_port=8000)
    source = pd.DataFrame({"label": [0, 1]})
    source.to_parquet(tmp_path / "input.parquet", index=False)
    manifest = training_manifest_factory()
    prediction = source.assign(
        predicted_probability_0=[0.9, 0.1], predicted_probability_1=[0.1, 0.9]
    )
    predict = Mock(return_value=prediction)
    monkeypatch.setattr(cli, "ServingSettings", lambda: settings)
    monkeypatch.setattr(tracking.TrainingManifest, "read", Mock(return_value=manifest))
    monkeypatch.setattr(batch_predict, "run_batch_prediction", predict)

    cli.main(
        [
            "batch-predict",
            "--use_case",
            "random_uc",
            "--input_dataset",
            "input.parquet",
            "--output_dataset",
            "predictions/random_uc_lr_split",
            "--model_manifest",
            "manifests/model.json",
        ]
    )

    assert predict.call_args.kwargs["use_case"] == random_use_case
    assert predict.call_args.kwargs["manifest"] is manifest
    pd.testing.assert_frame_equal(predict.call_args.kwargs["df"], source)
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "predictions/random_uc_lr_split"),
        prediction,
    )


def test_batch_predict_cli_timestamp_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = SimpleNamespace(data_dir=tmp_path, api_host="127.0.0.1", api_port=8000)
    source = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-01"])})
    source.to_parquet(tmp_path / "input.parquet", index=False)
    monkeypatch.setattr(cli, "ServingSettings", lambda: settings)
    monkeypatch.setattr(
        batch_predict, "run_batch_prediction", Mock(return_value=source)
    )
    cli.main(
        [
            "batch-predict",
            "--use_case",
            "random_uc",
            "--input_dataset",
            "input.parquet",
            "--output_dataset",
            "predictions",
            "--timestamp_column",
            "timestamp",
        ]
    )
    assert (tmp_path / "predictions/year=2026/month=1").is_dir()
