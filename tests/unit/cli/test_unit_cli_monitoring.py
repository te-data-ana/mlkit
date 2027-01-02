"""Test monitoring command-line behavior."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mlkit import cli
from mlkit.use_cases import UseCase

pytestmark = pytest.mark.usefixtures(
    "isolated_cli_environment", "synthetic_use_case_registry"
)


def test_package_main_dispatches_monitor_command(
    binary_use_case: UseCase, monkeypatch
) -> None:

    observed: dict[str, object] = {}

    def fake_run_monitoring(**kwargs: object) -> None:
        observed.update(kwargs)

    monitoring_module = importlib.import_module("mlkit.monitoring.core")
    monkeypatch.setattr(monitoring_module, "run_monitoring", fake_run_monitoring)

    cli.main(
        [
            "monitor",
            "--reference_csv",
            "reference.csv",
            "--analysis_csv",
            "analysis.csv",
            "--use_case",
            "binary_uc",
            "--output_dir",
            "reports",
        ]
    )

    assert observed == {
        "reference_csv": Path("reference.csv"),
        "analysis_csv": Path("analysis.csv"),
        "prediction_log": None,
        "error_log": None,
        "use_case": binary_use_case,
        "output_dir": Path("reports"),
    }


def test_package_main_builds_report_from_partitioned_datasets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlkit import data
    from mlkit.monitoring import core

    use_case = SimpleNamespace(time_column="event_date", event_time_column="event_date")
    datasets = {
        "partitioned": object(),
        "api_predictions": object(),
        "api_errors": object(),
    }
    loaded: list[tuple[str, str]] = []
    observed: dict[str, object] = {}

    def fake_read_parquet_dataset(
        dataset_name: str, timestamp_column: str, *, settings: object
    ) -> object:
        loaded.append((dataset_name, timestamp_column))
        return datasets[dataset_name]

    def fake_build_monitoring_report(**kwargs: object) -> None:
        observed.update(kwargs)

    monkeypatch.setattr(data, "read_parquet_dataset", fake_read_parquet_dataset)
    monkeypatch.setattr(core, "build_monitoring_report", fake_build_monitoring_report)
    monkeypatch.setattr(
        "mlkit.use_cases.get_use_case",
        lambda name: use_case,
    )

    cli.main(
        [
            "monitor",
            "--reference_dataset",
            "partitioned",
            "--analysis_dataset",
            "api_predictions",
            "--use_case",
            "alternate",
            "--error_dataset",
            "api_errors",
            "--output_dir",
            "reports",
        ]
    )

    assert loaded == [
        ("partitioned", "event_date"),
        ("api_predictions", "event_date"),
        ("api_errors", "event_date"),
    ]
    assert observed == {
        "reference": datasets["partitioned"],
        "analysis": datasets["api_predictions"],
        "use_case": use_case,
        "source_reference": "batch",
        "source_analysis": "api",
        "errors": datasets["api_errors"],
        "output_dir": Path("reports"),
    }


def test_package_main_uses_monitoring_model_manifest(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from mlkit import data
    from mlkit.monitoring import core
    from mlkit.tracking import TrainingManifest

    settings = SimpleNamespace(
        data_dir=tmp_path,
        api_host="127.0.0.1",
        api_port=8000,
    )
    manifest = SimpleNamespace(
        model=SimpleNamespace(model_name="churn-risk", model_version=11)
    )
    datasets = {"reference": object(), "analysis": object()}
    observed_report: dict[str, object] = {}
    observed_log: dict[str, object] = {}

    monkeypatch.setattr(cli, "RuntimeSettings", lambda: settings)

    def fake_read_parquet_dataset(
        dataset_name: str, timestamp_column: str, *, settings: object
    ) -> object:
        return datasets[dataset_name]

    monkeypatch.setattr(data, "read_parquet_dataset", fake_read_parquet_dataset)
    manifest_read = Mock(return_value=manifest)
    monkeypatch.setattr(TrainingManifest, "read", manifest_read)

    def fake_build_monitoring_report(**kwargs: object) -> str:
        observed_report.update(kwargs)
        return "report"

    def fake_log_monitoring_run(report: object, **kwargs: object) -> None:
        observed_log["report"] = report
        observed_log.update(kwargs)

    monkeypatch.setattr(core, "build_monitoring_report", fake_build_monitoring_report)
    monkeypatch.setattr(core, "log_monitoring_run", fake_log_monitoring_run)

    cli.main(
        [
            "monitor",
            "--reference_dataset",
            "reference",
            "--analysis_dataset",
            "analysis",
            "--use_case",
            "binary_uc",
            "--model_manifest",
            "manifests/churn-hgb-OOT_26Q2.json",
            "--mlflow_experiment_name",
            "churn-monitoring",
        ]
    )

    manifest_read.assert_called_once_with(
        tmp_path / "manifests/churn-hgb-OOT_26Q2.json"
    )
    assert observed_report == {
        "reference": datasets["reference"],
        "analysis": datasets["analysis"],
        "use_case": binary_use_case,
        "source_reference": "batch",
        "source_analysis": "api",
        "errors": None,
        "output_dir": tmp_path / "monitoring",
        "model_version": 11,
    }
    assert observed_log == {
        "report": "report",
        "settings": settings,
        "experiment_name": "churn-monitoring",
        "run_name": "monitoring",
        "tags": {
            "reference_input": "reference",
            "analysis_input": "analysis",
            "reference_name": "reference",
            "analysis_name": "analysis",
            "model_name": "churn-risk",
            "model_version": "11",
        },
    }


def test_package_main_rejects_monitor_manifest_with_explicit_model(
    capsys: pytest.CaptureFixture[str],
) -> None:

    with pytest.raises(SystemExit, match="2"):
        cli.main(
            [
                "monitor",
                "--reference_dataset",
                "reference",
                "--analysis_dataset",
                "analysis",
                "--use_case",
                "binary_uc",
                "--model_manifest",
                "manifests/model.json",
                "--model_version",
                "11",
            ]
        )

    assert "--model_manifest cannot be combined" in capsys.readouterr().err


def test_package_main_dispatches_api_file_monitoring_with_configured_error_log(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from mlkit.monitoring import core

    settings = SimpleNamespace(
        data_dir=tmp_path,
        prediction_log_path=tmp_path / "predictions.jsonl",
        error_log_path=tmp_path / "errors.jsonl",
        api_host="127.0.0.1",
        api_port=8000,
    )
    observed: dict[str, object] = {}

    def fake_run_monitoring(**kwargs: object) -> None:
        observed.update(kwargs)

    monkeypatch.setattr(cli, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(core, "run_monitoring", fake_run_monitoring)

    cli.main(
        [
            "monitor",
            "--reference_csv",
            "reference.csv",
            "--prediction_log",
            "custom_predictions.jsonl",
            "--use_case",
            "binary_uc",
        ]
    )

    assert observed == {
        "reference_csv": Path("reference.csv"),
        "analysis_csv": None,
        "prediction_log": Path("custom_predictions.jsonl"),
        "error_log": settings.error_log_path,
        "use_case": binary_use_case,
        "output_dir": tmp_path / "monitoring",
    }


def test_package_main_uses_selected_use_case_time_columns_for_monitoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlkit import data
    from mlkit.monitoring import core

    use_case = SimpleNamespace(
        name="alternate", time_column="event_date", event_time_column="event_date"
    )
    datasets = {"reference": object(), "analysis": object()}
    loaded: list[tuple[str, str]] = []

    def fake_read_parquet_dataset(
        dataset_name: str, timestamp_column: str, *, settings: object
    ) -> object:
        loaded.append((dataset_name, timestamp_column))
        return datasets[dataset_name]

    monkeypatch.setattr(
        "mlkit.use_cases.get_use_case",
        lambda name: use_case,
    )
    monkeypatch.setattr(data, "read_parquet_dataset", fake_read_parquet_dataset)
    monkeypatch.setattr(core, "build_monitoring_report", lambda **kwargs: None)

    cli.main(
        [
            "monitor",
            "--reference_dataset",
            "reference",
            "--analysis_dataset",
            "analysis",
            "--source_analysis",
            "batch",
            "--use_case",
            "alternate",
        ]
    )

    assert loaded == [
        ("reference", "event_date"),
        ("analysis", "event_date"),
    ]


@pytest.mark.parametrize(
    ("override", "expected_reference", "expected_analysis"),
    [(None, None, "timestamp"), ("event_date", "event_date", "event_date")],
)
def test_monitor_loads_undated_reference_and_dated_analysis(
    monkeypatch: pytest.MonkeyPatch,
    override: str | None,
    expected_reference: str | None,
    expected_analysis: str,
) -> None:
    import pandas as pd

    from mlkit import data
    from mlkit.monitoring import core

    loaded: list[tuple[str, str | None]] = []

    def fake_read(
        dataset_name: str, timestamp_column: str | None, *, settings: object
    ) -> pd.DataFrame:
        loaded.append((dataset_name, timestamp_column))
        return (
            pd.DataFrame({timestamp_column: []}) if timestamp_column else pd.DataFrame()
        )

    monkeypatch.setattr(data, "read_parquet_dataset", fake_read)
    monkeypatch.setattr(core, "build_monitoring_report", lambda **kwargs: None)
    arguments = [
        "monitor",
        "--reference_dataset",
        "reference",
        "--analysis_dataset",
        "analysis",
        "--error_dataset",
        "errors",
        "--use_case",
        "random_uc",
    ]
    if override is not None:
        arguments.extend(["--timestamp_column", override])
    cli.main(arguments)
    assert loaded == [
        ("reference", expected_reference),
        ("analysis", expected_analysis),
        ("errors", expected_analysis),
    ]
