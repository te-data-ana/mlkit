"""Test forecasting batch job behavior."""

from pathlib import Path

import pandas as pd
import pytest

from mlkit.forecasting.jobs import batch
from mlkit.use_cases import ForecastingUseCase


def test_predict_forecasting_job_writes_predictions(
    tmp_path: Path,
    forecast_case: ForecastingUseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    manifest = tmp_path / "forecast.json"
    manifest.write_text("{}")
    output = tmp_path / "predictions.parquet"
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

    monkeypatch.setattr(batch, "get_forecasting_use_case", lambda name: forecast_case)
    monkeypatch.setattr(
        batch.ForecastingManifest,
        "read",
        lambda path: object(),
    )
    monkeypatch.setattr(batch, "load_forecast_model", lambda **kwargs: SimpleModel())
    monkeypatch.setattr(
        batch,
        "read_forecast_history",
        lambda *args, **kwargs: history,
    )

    batch.predict_forecasting_job(
        use_case_name="sample",
        dataset_name="prepared",
        manifest_path=manifest,
        output_path=output,
    )

    result = pd.read_parquet(output)
    assert result["prediction"].tolist() == [3.0]


class SimpleModel:
    def predict(self, df):
        del df
        return pd.DataFrame(
            {
                "zone": ["a"],
                "time": pd.to_datetime(["2020-01-01 00:20"]),
                "prediction": [3.0],
            }
        )
