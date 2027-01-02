"""Test forecasting command-line behavior."""

import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from mlkit import cli

pytestmark = pytest.mark.usefixtures(
    "isolated_cli_environment", "synthetic_use_case_registry"
)


@pytest.mark.parametrize(
    ("command", "module", "function", "arguments", "expected"),
    [
        (
            "forecast-train",
            "mlkit.forecasting.jobs.training",
            "train_forecasting_job",
            [
                "--config",
                "config.yaml",
                "--dataset-name",
                "prepared",
                "--manifest",
                "manifest.json",
                "--metrics",
                "metrics.json",
                "--random_state",
                "19",
                "--training_random_state",
                "inherit",
                "--model_random_state",
                "0",
            ],
            {
                "config_path": Path("config.yaml"),
                "dataset_name": "prepared",
                "manifest_path": Path("manifest.json"),
                "random_state": 19,
                "training_random_state": "inherit",
                "model_random_state": 0,
            },
        ),
        (
            "forecast-predict",
            "mlkit.forecasting.jobs.batch",
            "predict_forecasting_job",
            [
                "--use-case",
                "sample",
                "--dataset-name",
                "prepared",
                "--manifest",
                "manifest.json",
                "--output",
                "out.parquet",
            ],
            {
                "use_case_name": "sample",
                "dataset_name": "prepared",
                "manifest_path": Path("manifest.json"),
                "output_path": Path("out.parquet"),
            },
        ),
    ],
)
def test_forecast_cli_dispatches_train_and_predict_commands(
    monkeypatch,
    command: str,
    module: str,
    function: str,
    arguments: list[str],
    expected: tuple,
) -> None:

    callback = Mock()
    monkeypatch.setattr(importlib.import_module(module), function, callback)
    cli.main([command, *arguments])
    if command == "forecast-train":
        callback.assert_called_once_with(**expected, metrics_path=Path("metrics.json"))
    else:
        callback.assert_called_once_with(**expected, start=None, end=None)


def test_forecast_cli_dispatches_dynamic_inputs(monkeypatch) -> None:

    callback = Mock()
    monkeypatch.setattr(
        importlib.import_module("mlkit.forecasting.jobs.training"),
        "train_forecasting_job",
        callback,
    )
    cli.main(
        [
            "forecast-train",
            "--config",
            "config.yaml",
            "--dataset-name",
            "prepared",
            "--manifest",
            "manifest.json",
            "--future-covariates",
            "weather.parquet",
        ]
    )
    assert callback.call_args.kwargs["future_covariates"] == Path("weather.parquet")


def test_forecast_train_cli_allows_default_manifest(monkeypatch) -> None:

    callback = Mock()
    monkeypatch.setattr(
        importlib.import_module("mlkit.forecasting.jobs.training"),
        "train_forecasting_job",
        callback,
    )
    cli.main(
        ["forecast-train", "--config", "config.yaml", "--dataset-name", "prepared"]
    )
    assert callback.call_args.kwargs["manifest_path"] is None


@pytest.mark.parametrize(
    "flag", ["--random_state", "--training_random_state", "--model_random_state"]
)
def test_forecast_cli_rejects_invalid_seeds(flag: str) -> None:

    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "forecast-train",
                "--config",
                "config.yaml",
                "--dataset-name",
                "prepared",
                "--manifest",
                "manifest.json",
                flag,
                "-1",
            ]
        )
    assert exc.value.code == 2


@pytest.mark.parametrize("max_target_gap", [None, 12])
def test_forecast_prepare_cli_dispatch(
    monkeypatch, forecast_case, max_target_gap
) -> None:
    import mlkit
    import mlkit.data.uci
    import mlkit.forecasting.preparation
    import mlkit.forecasting.preparation_pipeline
    import mlkit.use_cases

    fetch = Mock()
    prepare = Mock()
    preparation = Mock(include_other=("Other",))
    monkeypatch.setattr(mlkit.data.uci, "fetch_uci_snapshot", fetch)
    monkeypatch.setattr(
        mlkit.forecasting.preparation_pipeline,
        "prepare_uci_forecasting_snapshot",
        prepare,
    )
    monkeypatch.setattr(
        mlkit.use_cases, "get_forecasting_use_case", lambda name: forecast_case
    )
    monkeypatch.setattr(
        mlkit.forecasting.preparation,
        "get_uci_forecasting_preparation",
        lambda name: preparation,
    )
    cli.main(
        [
            "forecast-prepare",
            "--use-case",
            "sample",
            "--dataset-id",
            "123",
            "--snapshot-dir",
            "raw",
            "--dataset-name",
            "prepared",
            *(
                ["--max-target-gap", str(max_target_gap)]
                if max_target_gap is not None
                else []
            ),
        ]
    )
    fetch.assert_called_once_with(
        dataset_id=123, snapshot_dir=Path("raw"), include_other=("Other",)
    )
    prepare.assert_called_once_with(
        snapshot_dir=Path("raw"),
        dataset_name="prepared",
        use_case=forecast_case,
        preparation=preparation,
        max_target_gap=max_target_gap,
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--use-case", "sample"],
        ["--dataset-id", "123"],
        ["--use-case", "sample", "--dataset-id", "0"],
        ["--use-case", "sample", "--dataset-id", "1", "--max-target-gap", "0"],
        ["--use-case", "sample", "--dataset-id", "1", "--max-target-gap", "-1"],
        ["--use-case", "sample", "--dataset-id", "1", "--max-target-gap", "invalid"],
    ],
)
def test_forecast_prepare_rejects_invalid_arguments(arguments: list[str]) -> None:

    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "forecast-prepare",
                *arguments,
                "--snapshot-dir",
                "raw",
                "--dataset-name",
                "prepared",
            ]
        )
    assert exc.value.code == 2
