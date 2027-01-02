"""Test model-training command-line behavior."""

import importlib
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock

import pytest

from mlkit import cli
from mlkit.training import jobs


@pytest.mark.usefixtures("isolated_cli_environment", "synthetic_use_case_registry")
def test_cli_dispatches_train_command(monkeypatch) -> None:

    observed: dict[str, object] = {}
    train_module = importlib.import_module("mlkit.training.jobs")

    def fake_run_training_job(**kwargs: object) -> SimpleNamespace:
        observed["kwargs"] = kwargs
        return SimpleNamespace(
            model_config={"model_name": "test-model"},
            metrics={"roc_auc": 0.9},
        )

    monkeypatch.setattr(train_module, "run_training_job", fake_run_training_job)

    cli.main(
        [
            "train",
            "--config",
            "config.yaml",
            "--random_state",
            "19",
            "--training_random_state",
            "inherit",
            "--model_random_state",
            "0",
        ]
    )

    assert observed["kwargs"] == {
        "config_file": "config.yaml",
        "calibration_method": None,
        "n_jobs": None,
        "tune_model": None,
        "select_features": None,
        "register_model": None,
        "promote_model": None,
        "settings": ANY,
        "random_state": 19,
        "training_random_state": "inherit",
        "model_random_state": 0,
    }


@pytest.mark.usefixtures("synthetic_use_case_registry")
@pytest.mark.parametrize(
    ("registration_args", "expected_registration"),
    [
        (["--register-model"], True),
        (["--register-model", "false"], False),
        (["--no-register-model"], False),
    ],
)
@pytest.mark.usefixtures("isolated_cli_environment")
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
    monkeypatch.setattr(jobs, "run_training_job", training_job)

    cli.main(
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


@pytest.mark.usefixtures("synthetic_use_case_registry")
@pytest.mark.usefixtures("isolated_cli_environment")
def test_training_cli_requires_config(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="2"):
        cli.main(["train"])

    assert "--config" in capsys.readouterr().err
