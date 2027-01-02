"""Test forecasting history validation and preparation."""

from pathlib import Path

import pandas as pd
import pytest

from mlkit.config.settings import RuntimeSettings
from mlkit.data.storage import write_parquet_dataset
from mlkit.forecasting.data import read_forecast_history
from mlkit.use_cases import ForecastingUseCase


def test_read_forecast_history_selects_months_and_drops_partitions(
    tmp_path: Path, forecast_case: ForecastingUseCase
) -> None:
    settings = RuntimeSettings(project_root=tmp_path)
    times = pd.date_range("2020-01-30", periods=6, freq="D")
    history = pd.DataFrame(
        {
            "zone": ["b"] * 6 + ["a"] * 6,
            "time": list(times) * 2,
            "target": range(12),
        }
    )
    write_parquet_dataset(history, "history", "time", settings=settings)

    window = read_forecast_history(
        dataset_name="history",
        use_case=forecast_case,
        start="2020-02-01",
        end="2020-02-02",
        settings=settings,
    )
    assert list(window.columns) == ["zone", "time", "target"]
    assert window["zone"].tolist() == ["a", "a", "b", "b"]
    assert window["time"].min() == pd.Timestamp("2020-02-01")
    assert window["time"].max() == pd.Timestamp("2020-02-02")
    assert (
        len(
            read_forecast_history(
                dataset_name="history",
                use_case=forecast_case,
                settings=settings,
            )
        )
        == 12
    )
    with pytest.raises(ValueError, match="no rows"):
        read_forecast_history(
            dataset_name="history",
            use_case=forecast_case,
            start="2021-01-01",
            end="2021-01-02",
            settings=settings,
        )
