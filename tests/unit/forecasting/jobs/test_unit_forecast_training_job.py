"""Test forecasting training job behavior."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from mlkit.forecasting.jobs import training
from mlkit.forecasting.jobs.training import train_forecasting_job
from mlkit.use_cases import ForecastingUseCase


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
        training,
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


def test_train_forecasting_job_logs_metrics_and_returns_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
) -> None:
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        training, "get_forecasting_use_case", lambda name: forecast_case
    )
    history = pd.DataFrame(
        {
            "zone": ["a", "a"],
            "time": pd.to_datetime(
                ["2020-01-01", "2020-01-01 00:10"],
                format="mixed",
            ),
            "target": [1.0, 2.0],
        }
    )
    monkeypatch.setattr(training, "read_forecast_history", lambda **kwargs: history)
    result = SimpleNamespace(
        cutoff=pd.Timestamp("2020-01-01 00:10"),
        metrics={"val_prediction_mae": 0.5},
        predictions=pd.DataFrame(
            {
                "zone": ["a"],
                "origin": pd.to_datetime(["2020-01-01"]),
            }
        ),
    )
    monkeypatch.setattr(training, "train_forecast", lambda **kwargs: result)
    logged = {}
    monkeypatch.setattr(
        training,
        "log_forecast",
        lambda **kwargs: logged.update(kwargs),
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "use_case": "sample",
                "model": {"model_alias": "linreg"},
                "forecast": {
                    "min_history": 12,
                    "season_length": 6,
                    "features": {"lags": [1]},
                },
            }
        )
    )
    metrics = tmp_path / "metrics.json"

    returned = train_forecasting_job(
        config_path=config,
        dataset_name="prepared",
        metrics_path=metrics,
    )

    assert returned is result
    assert logged["use_case"] is forecast_case
    assert logged["register_model"] is False
    assert '"val_prediction_mae": 0.5' in metrics.read_text()
