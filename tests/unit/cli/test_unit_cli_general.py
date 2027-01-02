"""Test general command-line behavior."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mlkit import cli

pytestmark = pytest.mark.usefixtures(
    "isolated_cli_environment", "synthetic_use_case_registry"
)


@pytest.mark.smoke
def test_cli_prints_help_for_empty_args(capsys) -> None:

    try:
        cli.main([])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError(
            "Top-level CLI should exit with code 0 when no subcommand is provided."
        )

    captured = capsys.readouterr()
    assert "usage: mlkit" in captured.out
    assert "train" in captured.out
    assert "batch-predict" in captured.out
    assert "monitor" in captured.out
    assert "serve" in captured.out


def test_non_serving_command_does_not_read_serving_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv("MODEL_VERSION", "not-a-version")
    train_module = importlib.import_module("mlkit.training.jobs")
    monkeypatch.setattr(
        train_module,
        "run_training_job",
        Mock(
            return_value=SimpleNamespace(
                model_config={"model_name": "test"}, metrics={"roc_auc": 0.9}
            )
        ),
    )
    cli.main(["train", "--config", "config.yaml"])
