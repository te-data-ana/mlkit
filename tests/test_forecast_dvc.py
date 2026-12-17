"""DVC comparison of synthetic forecasting experiments."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml


@pytest.mark.dvc
@pytest.mark.integration
def test_dvc_compares_forecast_features_and_metrics(
    tmp_path: Path, history_df: pd.DataFrame
) -> None:
    def run(*args: str) -> str:
        return subprocess.run(
            args, cwd=tmp_path, check=True, capture_output=True, text=True, env=env
        ).stdout

    env = os.environ | {
        "MLKIT_PROJECT_ROOT": str(tmp_path),
        "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    run("git", "init", "-q")
    run("dvc", "init", "-q")
    (tmp_path / "params.yaml").write_text(
        yaml.safe_dump(
            {
                "use_case": "synthetic",
                "model_alias": "linreg",
                "min_history": 12,
                "mlforecast_params": {
                    "lags": [1, 6],
                    "lag_transforms": {
                        "RollingMean": [{"lags": [1], "grid": {"window_size": [2, 4]}}]
                    },
                },
            }
        )
    )
    history_df.to_parquet(tmp_path / "history.parquet", index=False)
    (tmp_path / "run.py").write_text(
        "from pathlib import Path\n"
        "from mlkit.use_cases import ForecastingUseCase, register_forecasting_use_case\n"
        "from mlkit.train import train_forecasting_job\n"
        "register_forecasting_use_case(ForecastingUseCase("
        "name='synthetic', description=None, series_column='zone', "
        "time_column='time', target_column='target', horizon=6, frequency='10min'))\n"
        "train_forecasting_job(Path('params.yaml'), Path('history.parquet'), "
        "Path('manifest.json'), metrics_path=Path('metrics.json'))\n"
    )
    (tmp_path / "dvc.yaml").write_text(
        yaml.safe_dump(
            {
                "stages": {
                    "train": {
                        "cmd": f"{sys.executable} run.py",
                        "deps": ["run.py", "history.parquet"],
                        "params": [
                            "use_case",
                            "model_alias",
                            "min_history",
                            "mlforecast_params",
                        ],
                        "outs": ["manifest.json"],
                        "metrics": ["metrics.json"],
                    }
                }
            }
        )
    )
    run(
        "git",
        "add",
        ".dvc",
        ".dvcignore",
        "params.yaml",
        "dvc.yaml",
        "run.py",
        "history.parquet",
    )
    run(
        "git",
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-qm",
        "baseline",
    )
    run("dvc", "exp", "run", "--name", "lags-6", "-S", "mlforecast_params.lags=[1,6]")
    run(
        "dvc",
        "exp",
        "run",
        "--name",
        "lags-12",
        "-S",
        "mlforecast_params.lags=[1,12]",
        "-S",
        "mlforecast_params.lag_transforms.RollingMean.0.grid.window_size=[2,6]",
    )
    shown = json.loads(run("dvc", "exp", "show", "--json"))
    text = json.dumps(shown)
    assert "lags-6" in text
    assert "lags-12" in text
    assert "test_prediction_mae" in text
    assert "[1, 6]" in text
    assert "[1, 12]" in text
    assert "[2, 6]" in text
