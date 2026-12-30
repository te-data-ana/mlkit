"""DVC comparison of synthetic forecasting experiments."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mlkit.config.settings import RuntimeSettings
from mlkit.data.storage import write_parquet_dataset


@pytest.mark.dvc
@pytest.mark.integration
def test_dvc_tracks_forecast_seed_overrides(tmp_path: Path) -> None:
    def run(*args: str) -> str:
        return subprocess.run(
            args, cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout

    run("dvc", "init", "--no-scm", "-q")
    params = {
        "random_state": 42,
        "seeds": {"training": "inherit", "model": "inherit"},
    }
    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
    (tmp_path / "dvc.yaml").write_text(
        yaml.safe_dump(
            {
                "stages": {
                    "train": {
                        "cmd": f"{sys.executable} -c \"print('trained')\"",
                        "params": ["random_state", "seeds.training", "seeds.model"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    run("dvc", "repro", "train")
    for key in ("training", "model"):
        params["seeds"][key] = 17
        params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
        assert "train" in json.loads(run("dvc", "status", "--json"))
        run("dvc", "repro", "train")


@pytest.mark.dvc
@pytest.mark.integration
def test_dvc_tracks_forecast_preparation_parameters(tmp_path: Path) -> None:
    def run(*args: str) -> str:
        return subprocess.run(
            args, cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout

    run("dvc", "init", "--no-scm", "-q")
    params = {
        "use_case": "synthetic",
        "dataset_id": 123,
        "preparation": {"max_target_gap": 2},
    }
    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
    (tmp_path / "prepare.py").write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--dataset-id', type=int)\n"
        "parser.add_argument('--use-case')\n"
        "parser.add_argument('--max-target-gap', type=int)\n"
        "result = vars(parser.parse_args())\n"
        "result['time_format'] = Path('preparation.txt').read_text()\n"
        "Path('prepared.json').write_text(json.dumps(result))\n",
        encoding="utf-8",
    )
    (tmp_path / "preparation.txt").write_text("%Y-%m-%d %H:%M", encoding="utf-8")
    (tmp_path / "dvc.yaml").write_text(
        yaml.safe_dump(
            {
                "vars": ["params.yaml"],
                "stages": {
                    "prepare": {
                        "cmd": (
                            f"{sys.executable} prepare.py --use-case ${{use_case}} "
                            "--dataset-id ${dataset_id} "
                            "--max-target-gap ${preparation.max_target_gap}"
                        ),
                        "deps": ["prepare.py", "preparation.txt"],
                        "params": [
                            "use_case",
                            "dataset_id",
                            "preparation.max_target_gap",
                        ],
                        "outs": ["prepared.json"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    run("dvc", "repro", "prepare")
    output = json.loads((tmp_path / "prepared.json").read_text())
    assert output == {
        "dataset_id": 123,
        "max_target_gap": 2,
        "time_format": "%Y-%m-%d %H:%M",
        "use_case": "synthetic",
    }
    for key, value in (("dataset_id", 456), ("time_format", "%d/%m/%Y %H:%M")):
        if key == "dataset_id":
            params[key] = value
            params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
        else:
            (tmp_path / "preparation.txt").write_text(value, encoding="utf-8")
        assert "prepare" in json.loads(run("dvc", "status", "--json"))
        run("dvc", "repro", "prepare")
        assert json.loads((tmp_path / "prepared.json").read_text())[key] == value
    params["preparation"]["max_target_gap"] = 3
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
    assert "prepare" in json.loads(run("dvc", "status", "--json"))
    run("dvc", "repro", "prepare")
    assert json.loads((tmp_path / "prepared.json").read_text())["max_target_gap"] == 3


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
                "model": {"model_alias": "linreg"},
                "forecast": {
                    "min_history": 12,
                    "season_length": 6,
                    "features": {
                        "lags": [1, 6],
                        "lag_transforms": {
                            "RollingMean": [
                                {"lags": [1], "grid": {"window_size": [2, 4]}}
                            ]
                        },
                    },
                },
            }
        )
    )
    write_parquet_dataset(
        df=history_df,
        dataset_name="history",
        timestamp_column="time",
        settings=RuntimeSettings(project_root=tmp_path),
    )
    (tmp_path / "run.py").write_text(
        "from pathlib import Path\n"
        "from mlkit.use_cases import ForecastingUseCase, register_forecasting_use_case\n"
        "from mlkit.forecasting.jobs.training import train_forecasting_job\n"
        "register_forecasting_use_case(ForecastingUseCase("
        "name='synthetic', description=None, series_column='zone', "
        "time_column='time', target_column='target', horizon=6, frequency='10min'))\n"
        "train_forecasting_job(Path('params.yaml'), 'history', "
        "Path('manifest.json'), metrics_path=Path('metrics.json'))\n"
    )
    (tmp_path / "dvc.yaml").write_text(
        yaml.safe_dump(
            {
                "stages": {
                    "train": {
                        "cmd": f"{sys.executable} run.py",
                        "deps": ["run.py", "data/history"],
                        "params": [
                            "use_case",
                            "model",
                            "forecast",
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
        "data/history",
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
    run("dvc", "exp", "run", "--name", "lags-6", "-S", "forecast.features.lags=[1,6]")
    run(
        "dvc",
        "exp",
        "run",
        "--name",
        "lags-12",
        "-S",
        "forecast.features.lags=[1,12]",
        "-S",
        "forecast.features.lag_transforms.RollingMean.0.grid.window_size=[2,6]",
    )
    shown = json.loads(run("dvc", "exp", "show", "--json"))
    text = json.dumps(shown)
    assert "lags-6" in text
    assert "lags-12" in text
    assert "val_prediction_mae" in text
    assert "[1, 6]" in text
    assert "[1, 12]" in text
    assert "[2, 6]" in text
