"""Test serving command-line behavior."""

import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mlkit import cli

pytestmark = pytest.mark.usefixtures(
    "isolated_cli_environment", "synthetic_use_case_registry"
)


def test_package_main_passes_manifest_to_api_for_serving(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import uvicorn

    settings = SimpleNamespace(
        data_dir=tmp_path,
        api_host="127.0.0.1",
        api_port=8000,
    )
    run = Mock()
    monkeypatch.setattr(cli, "ServingSettings", lambda: settings)
    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.delenv("MODEL_MANIFEST", raising=False)

    cli.main(
        [
            "serve",
            "--model_manifest",
            "manifests/unregistered.json",
            "--use_case",
            "binary_uc",
        ]
    )

    assert os.environ["MODEL_MANIFEST"] == str(tmp_path / "manifests/unregistered.json")
    run.assert_called_once_with(
        "mlkit.serving.api:create_app_from_environment",
        host="127.0.0.1",
        port=8000,
        reload=False,
        factory=True,
    )


def test_cli_port_override_wins_over_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import uvicorn

    monkeypatch.setenv("API_PORT", "not-a-port")
    monkeypatch.delenv("USE_CASE", raising=False)
    monkeypatch.delenv("MODEL_MANIFEST", raising=False)
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    cli.main(
        [
            "serve",
            "--use_case",
            "binary_uc",
            "--model_manifest",
            str(tmp_path / "manifest.json"),
            "--port",
            "9123",
        ]
    )
    assert run.call_args.kwargs["port"] == 9123


def test_cli_dispatches_serve_command(monkeypatch) -> None:

    called = {}

    class FakeUvicorn:
        @staticmethod
        def run(app: str, host: str, port: int, reload: bool, factory: bool) -> None:
            called["app"] = app
            called["host"] = host
            called["port"] = port
            called["reload"] = reload
            called["factory"] = factory

    fake_uvicorn_module = type("module", (), {"run": staticmethod(FakeUvicorn.run)})
    monkeypatch.setitem(importlib.sys.modules, "uvicorn", fake_uvicorn_module)
    monkeypatch.setenv("MODEL_NAME", "churn-rf-OOT_26Q2")

    cli.main(
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--reload",
            "--use_case",
            "binary_uc",
        ]
    )

    assert called == {
        "app": "mlkit.serving.api:create_app_from_environment",
        "host": "0.0.0.0",
        "port": 9000,
        "reload": True,
        "factory": True,
    }
