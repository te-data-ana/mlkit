"""Test command-line batch prediction behavior."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pandas as pd
import pytest

from mlkit import cli, data
from mlkit.data import storage
from mlkit.serving import batch
from mlkit.tracking.manifest import TrainingManifest
from mlkit.use_cases import UseCase

pytestmark = pytest.mark.usefixtures(
    "isolated_cli_environment", "synthetic_use_case_registry"
)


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
    monkeypatch.setattr(cli, "ServingSettings", lambda: settings)
    monkeypatch.setattr(data, "load_raw_data", load_raw_data)
    monkeypatch.setattr(batch, "run_batch_prediction", predict)

    cli.main(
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

    monkeypatch.setattr(cli, "ServingSettings", lambda: settings)
    monkeypatch.setattr(data, "load_raw_data", Mock(return_value=input_df))
    monkeypatch.setattr(tracking.TrainingManifest, "read", Mock(return_value=manifest))
    monkeypatch.setattr(batch, "run_batch_prediction", predict)

    cli.main(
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

    monkeypatch.setattr(cli, "ServingSettings", lambda: settings)
    monkeypatch.setattr(data, "load_raw_data", Mock(return_value=input_df))
    monkeypatch.setattr(tracking.TrainingManifest, "read", Mock(return_value=manifest))
    monkeypatch.setattr(batch, "run_batch_prediction", predict)

    cli.main(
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
        cli,
        "ServingSettings",
        lambda: SimpleNamespace(
            data_dir=Path("data"),
            api_host="127.0.0.1",
            api_port=8000,
        ),
    )
    monkeypatch.setattr(storage, "read_parquet_dataset", read_dataset)
    monkeypatch.setattr(batch, "run_batch_prediction", predict)
    monkeypatch.setattr(storage, "write_parquet_dataset", write_dataset)

    cli.main(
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


def test_batch_predict_cli_rejects_timestamp_free_date_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        cli,
        "ServingSettings",
        lambda: SimpleNamespace(data_dir=tmp_path),
    )
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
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
        cli.main(["batch-predict", "--use_case", "binary_uc", *arguments])

    assert exc_info.value.code == 2
    assert error_message in capsys.readouterr().err
