"""Unit checks for forecast job imports, validation, and seed handling."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mlkit.forecasting.jobs import training as forecast_training
from mlkit.forecasting.jobs.training import train_forecasting_job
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
