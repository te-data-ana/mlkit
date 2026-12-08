import logging
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import mlkit
from mlkit import batch_predict, data
from mlkit.data import storage
from mlkit.monitoring.core import build_monitoring_report
from mlkit.serving.model_loader import LoadedModel, ModelMetadata
from mlkit.serving.predictor import Predictor
from mlkit.tracking.manifest import TrainingManifest
from mlkit.tracking.registry import ModelRegistry
from mlkit.training import TrainingResult
from mlkit.use_cases import ClassTargetValues, UseCase

pytestmark = pytest.mark.usefixtures("synthetic_use_case_registry")


@pytest.mark.unit
def test_batch_predict_cli_reads_csv_and_writes_predictions(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_df = pd.DataFrame({"age": [45], "tenure": [24]})
    prediction_df = pd.DataFrame(
        {
            "predicted_probability_0": [0.2],
            "predicted_probability_1": [0.8],
            "predicted_value": [1],
        },
        index=input_df.index,
    )
    settings = SimpleNamespace(
        data_dir=tmp_path,
        api_host="127.0.0.1",
        api_port=8000,
    )
    load_raw_data = Mock(return_value=input_df)
    predict = Mock(return_value=prediction_df)
    monkeypatch.setattr(mlkit, "ServingSettings", lambda: settings)
    monkeypatch.setattr(data, "load_raw_data", load_raw_data)
    monkeypatch.setattr(batch_predict, "run_batch_prediction", predict)

    mlkit.main(
        [
            "batch-predict",
            "--input_csv",
            "customers.csv",
            "--output_csv",
            "predictions.csv",
            "--index_col",
            "customer_id",
            "--use_case",
            "binary_uc",
        ]
    )

    load_raw_data.assert_called_once_with(
        file_name="customers.csv",
        index_col="customer_id",
        data_dir=tmp_path / "raw",
    )
    predict.assert_called_once_with(
        df=input_df,
        use_case=binary_use_case,
        model_name=None,
        model_version=None,
        manifest=None,
        settings=settings,
        add_prediction_timestamp=False,
    )

    output_path = tmp_path / "csv_predictions/predictions.csv"
    assert output_path.exists()
    pd.testing.assert_frame_equal(
        pd.read_csv(output_path, index_col=0),
        prediction_df,
    )


@pytest.mark.unit
@pytest.mark.parametrize("target_classes", [(0, 1), (0, 1, 2)])
def test_run_batch_prediction_validates_and_returns_prediction_dataframe(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    target_classes: tuple[int, ...],
) -> None:
    use_case = replace(binary_use_case, target_values=ClassTargetValues(target_classes))
    input_df = pd.DataFrame({"age": [45]})
    validated_df = pd.DataFrame({"age": [45]})
    probability = 1 / len(target_classes)
    prediction_df = pd.DataFrame(
        {f"predicted_probability_{label}": [probability] for label in target_classes}
    )

    validate_data = Mock(return_value=validated_df)
    load_model = Mock(return_value=Mock())
    predictor = Mock()
    predictor.predict_batch.return_value = prediction_df
    monkeypatch.setattr(batch_predict, "validate_data", validate_data)
    monkeypatch.setattr(batch_predict, "load_model", load_model)
    monkeypatch.setattr(batch_predict, "Predictor", Mock(return_value=predictor))

    with caplog.at_level(logging.INFO, logger=batch_predict.logger.name):
        result = batch_predict.run_batch_prediction(df=input_df, use_case=use_case)

    validate_data.assert_called_once_with(df=input_df, use_case=use_case)
    load_model.assert_called_once_with(
        use_case=use_case,
        tracking_uri=None,
        model_name=None,
        model_alias=None,
        model_version=None,
        manifest=None,
        settings=None,
    )
    predictor.predict_batch.assert_called_once_with(
        df=validated_df, add_prediction_timestamp=False
    )
    pd.testing.assert_frame_equal(result, prediction_df)
    for label in target_classes:
        assert (
            f"Average predicted probability for class {label}: {probability:.4f}"
            in caplog.text
        )


@pytest.mark.unit
def test_run_batch_prediction_uses_exact_model_version(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    load_model = Mock(return_value=Mock())
    predictor = Mock()
    predictor.predict_batch.return_value = pd.DataFrame(
        {"predicted_probability_0": [0.3], "predicted_probability_1": [0.7]}
    )

    monkeypatch.setattr(batch_predict, "validate_data", lambda df, use_case: df)
    monkeypatch.setattr(batch_predict, "load_model", load_model)
    monkeypatch.setattr(batch_predict, "Predictor", Mock(return_value=predictor))

    batch_predict.run_batch_prediction(
        df=pd.DataFrame({"age": [30]}),
        use_case=binary_use_case,
        model_name="churn-risk",
        model_version=8,
    )

    load_model.assert_called_once_with(
        use_case=binary_use_case,
        tracking_uri=None,
        model_name="churn-risk",
        model_alias=None,
        model_version=8,
        manifest=None,
        settings=None,
    )


@pytest.mark.unit
def test_run_batch_prediction_uses_manifest(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    training_manifest_factory: TrainingManifest,
) -> None:
    manifest = training_manifest_factory()
    manifest = replace(
        manifest,
        model=replace(manifest.model, model_version=None),
    )
    load_model = Mock(return_value=Mock())
    predictor = Mock()
    predictor.predict_batch.return_value = pd.DataFrame(
        {"predicted_probability_0": [0.3], "predicted_probability_1": [0.7]}
    )
    monkeypatch.setattr(batch_predict, "validate_data", lambda df, use_case: df)
    monkeypatch.setattr(batch_predict, "load_model", load_model)
    monkeypatch.setattr(batch_predict, "Predictor", Mock(return_value=predictor))

    batch_predict.run_batch_prediction(
        df=pd.DataFrame({"age": [30]}),
        use_case=binary_use_case,
        manifest=manifest,
    )

    load_model.assert_called_once_with(
        use_case=binary_use_case,
        tracking_uri=None,
        model_name=None,
        model_alias=None,
        model_version=None,
        manifest=manifest,
        settings=None,
    )


@pytest.mark.unit
def test_batch_predict_cli_reads_model_manifest(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    training_manifest_factory: TrainingManifest,
) -> None:
    from mlkit import tracking

    settings = SimpleNamespace(
        data_dir=tmp_path,
        api_host="127.0.0.1",
        api_port=8000,
    )
    input_df = pd.DataFrame({"age": [35]})
    prediction_df = pd.DataFrame(
        {"predicted_probability_0": [0.3], "predicted_probability_1": [0.7]}
    )
    manifest = training_manifest_factory()
    predict = Mock(return_value=prediction_df)

    monkeypatch.setattr(mlkit, "ServingSettings", lambda: settings)
    monkeypatch.setattr(data, "load_raw_data", Mock(return_value=input_df))
    monkeypatch.setattr(tracking.TrainingManifest, "read", Mock(return_value=manifest))
    monkeypatch.setattr(batch_predict, "run_batch_prediction", predict)

    mlkit.main(
        [
            "batch-predict",
            "--input_csv",
            "inference.csv",
            "--output_csv",
            str(tmp_path / "custom/scored.csv"),
            "--model_manifest",
            str(tmp_path / "manifest.json"),
            "--use_case",
            "binary_uc",
        ]
    )

    predict.assert_called_once_with(
        df=input_df,
        use_case=binary_use_case,
        model_name=None,
        model_version=None,
        manifest=manifest,
        settings=settings,
        add_prediction_timestamp=False,
    )
    assert (tmp_path / "custom/scored.csv").exists()


@pytest.mark.unit
def test_batch_predict_cli_reads_unregistered_model_manifest(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    training_manifest_factory: TrainingManifest,
) -> None:
    from mlkit import tracking

    settings = SimpleNamespace(
        data_dir=tmp_path,
        api_host="127.0.0.1",
        api_port=8000,
    )
    input_df = pd.DataFrame({"age": [35]})
    prediction_df = pd.DataFrame(
        {"predicted_probability_0": [0.3], "predicted_probability_1": [0.7]}
    )
    manifest = training_manifest_factory()
    manifest = replace(
        manifest,
        model=replace(manifest.model, model_version=None),
    )
    predict = Mock(return_value=prediction_df)

    monkeypatch.setattr(mlkit, "ServingSettings", lambda: settings)
    monkeypatch.setattr(data, "load_raw_data", Mock(return_value=input_df))
    monkeypatch.setattr(tracking.TrainingManifest, "read", Mock(return_value=manifest))
    monkeypatch.setattr(batch_predict, "run_batch_prediction", predict)

    mlkit.main(
        [
            "batch-predict",
            "--input_csv",
            "inference.csv",
            "--output_csv",
            "scored.csv",
            "--model_manifest",
            str(tmp_path / "manifest.json"),
            "--use_case",
            "binary_uc",
        ]
    )

    predict.assert_called_once_with(
        df=input_df,
        use_case=binary_use_case,
        model_name=None,
        model_version=None,
        manifest=manifest,
        settings=settings,
        add_prediction_timestamp=False,
    )


@pytest.mark.unit
def test_batch_prediction_logs_and_reraises_on_failure(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        batch_predict,
        "validate_data",
        Mock(side_effect=RuntimeError("boom")),
    )
    log_exception = Mock()
    monkeypatch.setattr(batch_predict.logger, "exception", log_exception)

    with pytest.raises(RuntimeError, match="boom"):
        batch_predict.run_batch_prediction(
            df=pd.DataFrame({"age": [45]}),
            use_case=binary_use_case,
        )

    log_exception.assert_called_once()


@pytest.mark.unit
def test_batch_predict_cli_reads_and_writes_partitioned_data(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_df = pd.DataFrame({"reference_date": pd.to_datetime(["2026-02-15"])})
    prediction_df = input_df.assign(
        predicted_probability_0=[0.3], predicted_probability_1=[0.7]
    )
    read_dataset = Mock(return_value=input_df)
    predict = Mock(return_value=prediction_df)
    write_dataset = Mock()

    monkeypatch.setattr(
        mlkit,
        "ServingSettings",
        lambda: SimpleNamespace(
            data_dir=Path("data"),
            api_host="127.0.0.1",
            api_port=8000,
        ),
    )
    monkeypatch.setattr(storage, "read_parquet_dataset", read_dataset)
    monkeypatch.setattr(batch_predict, "run_batch_prediction", predict)
    monkeypatch.setattr(storage, "write_parquet_dataset", write_dataset)

    mlkit.main(
        [
            "batch-predict",
            "--input_dataset",
            "partitioned",
            "--start_date",
            "2026-02-01",
            "--end_date",
            "2026-02-28",
            "--use_case",
            "binary_uc",
        ]
    )

    read_dataset.assert_called_once_with(
        dataset_name="partitioned",
        timestamp_column="reference_date",
        start="2026-02-01",
        end="2026-02-28",
        settings=ANY,
    )
    predict.assert_called_once_with(
        df=input_df,
        use_case=binary_use_case,
        model_name=None,
        model_version=None,
        manifest=None,
        settings=ANY,
        add_prediction_timestamp=False,
    )
    write_dataset.assert_called_once_with(
        df=prediction_df,
        dataset_name="batch_predictions",
        timestamp_column="reference_date",
        overwrite_partitions=True,
        settings=ANY,
    )


@pytest.mark.unit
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
    monkeypatch.setattr(mlkit, "ServingSettings", lambda: settings)
    monkeypatch.setattr(tracking.TrainingManifest, "read", Mock(return_value=manifest))
    monkeypatch.setattr(batch_predict, "run_batch_prediction", predict)

    mlkit.main(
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


@pytest.mark.unit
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
    monkeypatch.setattr(mlkit, "ServingSettings", lambda: settings)
    monkeypatch.setattr(batch_predict, "validate_data", lambda df, use_case: df)
    monkeypatch.setattr(
        batch_predict,
        "load_model",
        lambda **kwargs: LoadedModel(
            Model(), ModelMetadata("model", None, 1, 0.5), random_use_case
        ),
    )
    monkeypatch.setattr(Predictor, "_timestamp", staticmethod(lambda: prediction_time))

    mlkit.main(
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


@pytest.mark.unit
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
    monkeypatch.setattr(mlkit, "ServingSettings", lambda: settings)
    monkeypatch.setattr(batch_predict, "validate_data", lambda df, use_case: df)
    monkeypatch.setattr(
        batch_predict,
        "load_model",
        lambda **kwargs: LoadedModel(
            Model(), ModelMetadata("model", None, 1, 0.5), binary_use_case
        ),
    )
    monkeypatch.setattr(Predictor, "_timestamp", staticmethod(lambda: prediction_time))

    mlkit.main(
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


@pytest.mark.unit
def test_batch_predict_cli_timestamp_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = SimpleNamespace(data_dir=tmp_path, api_host="127.0.0.1", api_port=8000)
    source = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-01"])})
    source.to_parquet(tmp_path / "input.parquet", index=False)
    monkeypatch.setattr(mlkit, "ServingSettings", lambda: settings)
    monkeypatch.setattr(
        batch_predict, "run_batch_prediction", Mock(return_value=source)
    )
    mlkit.main(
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


@pytest.mark.unit
def test_batch_predict_cli_rejects_timestamp_free_date_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        mlkit,
        "ServingSettings",
        lambda: SimpleNamespace(data_dir=tmp_path),
    )
    with pytest.raises(SystemExit) as exc_info:
        mlkit.main(
            [
                "batch-predict",
                "--use_case",
                "random_uc",
                "--input_dataset",
                "input.parquet",
                "--model_manifest",
                "missing.json",
                "--start_date",
                "2026-01-01",
                "--end_date",
                "2026-02-01",
            ]
        )
    assert exc_info.value.code == 2
    assert "Date bounds require a timestamp column" in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.parametrize(
    ("arguments", "error_message"),
    [
        (
            ["--input_csv", "input.csv"],
            "CSV input requires --output_csv",
        ),
        (
            [
                "--input_dataset",
                "partitioned",
                "--output_csv",
                "output.csv",
            ],
            "Partitioned input cannot use --output_csv",
        ),
        (
            ["--input_dataset", "partitioned", "--start_date", "2026-01-01"],
            "--start_date and --end_date must be provided together",
        ),
        (
            [
                "--input_csv",
                "input.csv",
                "--output_csv",
                "output.csv",
                "--start_date",
                "2026-01-01",
                "--end_date",
                "2026-01-31",
            ],
            "Date bounds can only be used with partitioned input",
        ),
        (
            ["--input_dataset", "partitioned", "--index_col", "customer_id"],
            "--index_col can only be used with CSV input",
        ),
    ],
)
def test_batch_predict_cli_rejects_invalid_arguments(
    arguments: list[str],
    error_message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        mlkit.main(["batch-predict", "--use_case", "binary_uc", *arguments])

    assert exc_info.value.code == 2
    assert error_message in capsys.readouterr().err


@pytest.mark.integration
def test_batch_prediction_uses_registered_model(
    binary_use_case: UseCase,
    generated_inference_csv: Path,
    registered_model: dict[str, object],
) -> None:
    result = registered_model["result"]
    assert isinstance(result, TrainingResult)
    assert isinstance(result.trained_pipeline, Pipeline)
    assert result.feature_names_in and result.feature_names_out
    for metric in ("roc_auc", "accuracy", "brier_score"):
        assert 0 <= result.metrics[metric] <= 1
    assert result.metrics["fit_time_sec"] >= 0

    input_df = data.load_raw_data(
        file_name=generated_inference_csv.name,
        index_col="customer_id",
        data_dir=generated_inference_csv.parent,
    )

    predictions = batch_predict.run_batch_prediction(
        df=input_df,
        use_case=binary_use_case,
        tracking_uri=str(registered_model["tracking_uri"]),
        model_name=str(registered_model["model_name"]),
        model_alias=str(registered_model["model_alias"]),
    )

    assert len(predictions) == len(pd.read_csv(generated_inference_csv))
    assert predictions["predicted_probability_1"].between(0, 1).all()
    assert predictions["predicted_value"].isin([0, 1]).all()
    registry = ModelRegistry()
    model_version = registry.get_model_version_by_alias(
        model_name=str(registered_model["model_name"]),
        model_alias=str(registered_model["model_alias"]),
    )
    run = registry.client.get_run(model_version.run_id)
    threshold = float(run.data.params["class_threshold"])
    assert (predictions["threshold"] == threshold).all()
    assert predictions["model_version"].notna().all()
