"""Test data-related command-line behavior."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY

import pytest

from mlkit import cli
from mlkit.use_cases import UseCase

pytestmark = pytest.mark.usefixtures(
    "isolated_cli_environment", "synthetic_use_case_registry"
)


def test_package_main_dispatches_prepare_data(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from mlkit import data
    from mlkit.data import storage

    raw_data = object()
    validated_data = object()
    observed: dict[str, object] = {}
    monkeypatch.setattr(
        cli,
        "RuntimeSettings",
        lambda: SimpleNamespace(
            data_dir=tmp_path,
            api_host="127.0.0.1",
            api_port=8000,
        ),
    )

    def fake_load_raw_data(**kwargs: object) -> object:
        observed["load"] = kwargs
        return raw_data

    def fake_validate_data(df: object, use_case: object) -> object:
        observed["validated_input"] = df
        observed["use_case"] = use_case
        return validated_data

    def fake_write_parquet_dataset(**kwargs: object) -> None:
        observed["write"] = kwargs

    monkeypatch.setattr(data, "load_raw_data", fake_load_raw_data)
    monkeypatch.setattr(data, "validate_data", fake_validate_data)
    monkeypatch.setattr(
        storage,
        "write_parquet_dataset",
        fake_write_parquet_dataset,
    )

    cli.main(["prepare-data", "--input_csv", "training.csv", "--use_case", "binary_uc"])

    assert observed == {
        "load": {"file_name": "training.csv", "data_dir": tmp_path / "raw"},
        "validated_input": raw_data,
        "use_case": binary_use_case,
        "write": {
            "df": validated_data,
            "dataset_name": "partitioned",
            "timestamp_column": "reference_date",
            "overwrite_partitions": True,
            "settings": ANY,
        },
    }


def test_package_main_dispatches_create_split(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from mlkit.data import splitting

    use_case = SimpleNamespace(time_column="event_date", split_strategy="temporal")
    observed: dict[str, object] = {}

    def fake_create_split(use_case: object, **kwargs: object) -> dict[str, str]:
        observed["use_case"] = use_case
        observed.update(kwargs)
        return {"strategy": "temporal"}

    settings = SimpleNamespace(data_dir=tmp_path)
    monkeypatch.setattr(cli, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(
        splitting,
        "create_split",
        fake_create_split,
    )
    monkeypatch.setattr(
        "mlkit.use_cases.get_use_case",
        lambda name: use_case,
    )

    cli.main(
        [
            "create-split",
            "--dataset_name",
            "partitioned",
            "--use_case",
            "alternate",
            "--start_date",
            "2026-01-01",
            "--end_date",
            "2026-06-30",
            "--split_name",
            "pytest",
            "--random_state",
            "19",
            "--split_random_state",
            "7",
        ]
    )

    assert observed == {
        "use_case": use_case,
        "dataset_name": "partitioned",
        "input_parquet": None,
        "start_date": "2026-01-01",
        "end_date": "2026-06-30",
        "split_name": "pytest",
        "random_state": 7,
        "validation_fraction": 0.1,
        "test_fraction": 0.1,
        "monitoring_fraction": 0.1,
        "settings": settings,
    }


@pytest.mark.parametrize(
    ("use_case", "args", "message"),
    [
        ("binary_uc", [], "Temporal splitting requires"),
        ("random_uc", [], "Random splitting requires"),
        (
            "random_uc",
            ["--input_parquet", "data.parquet", "--start_date", "2024-01-01"],
            "Random splitting requires",
        ),
    ],
)
def test_create_split_rejects_incompatible_arguments(
    use_case: str, args: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:

    with pytest.raises(SystemExit):
        cli.main(["create-split", "--use_case", use_case, *args])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "function_name", "dataset_name"),
    [
        ("ingest-prediction-logs", "ingest_prediction_logs", "api_predictions"),
        ("ingest-error-logs", "ingest_error_logs", "api_errors"),
    ],
)
def test_package_main_dispatches_log_ingestion(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    function_name: str,
    dataset_name: str,
) -> None:

    ingestion = importlib.import_module("mlkit.data.ingestion")
    observed: dict[str, str] = {}
    use_case = SimpleNamespace(time_column="event_date", event_time_column="event_date")

    def fake_ingest(
        dataset_name: str, timestamp_column: str, *, settings: object
    ) -> None:
        observed["dataset_name"] = dataset_name
        observed["timestamp_column"] = timestamp_column

    monkeypatch.setattr(ingestion, function_name, fake_ingest)
    monkeypatch.setattr(
        "mlkit.use_cases.get_use_case",
        lambda name: use_case,
    )

    cli.main([command, "--use_case", "alternate"])

    assert observed == {
        "dataset_name": dataset_name,
        "timestamp_column": "event_date",
    }
