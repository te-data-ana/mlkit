"""Tests for preparing the Tetouan power consumption forecasting dataset."""

from pathlib import Path

import pandas as pd
from use_cases.power_cons import POWER_CONS_USE_CASE
from use_cases.power_cons.preparation import POWER_CONS_PREPARATION

from mlkit.config.settings import RuntimeSettings
from mlkit.forecasting.preparation_pipeline import prepare_uci_forecasting_snapshot


def test_prepare_reshapes_zone_targets_and_broadcasts_weather(tmp_path: Path) -> None:
    use_case = POWER_CONS_USE_CASE
    series_column = use_case.series_column
    time_column = use_case.time_column
    target_column = use_case.target_column
    times = pd.date_range("2017-01-01", periods=4, freq="10min")
    pd.DataFrame(
        {
            "DateTime": times.strftime("%m/%d/%Y %H:%M"),
            "Temperature": [1, 2, 3, 4],
            "Wind Speed": [5, 6, 7, 8],
            "Humidity": [9, 10, 11, 12],
        }
    ).to_parquet(tmp_path / "features.parquet")
    pd.DataFrame(
        {
            "Zone 1 Power Consumption": [1, 2, 3, 4],
            "Zone 2 Power Consumption": [5, 6, 7, 8],
            "Zone 3 Power Consumption": [9, 10, 11, 12],
        }
    ).to_parquet(tmp_path / "targets.parquet")
    prepare_uci_forecasting_snapshot(
        snapshot_dir=tmp_path,
        dataset_name="prepared",
        use_case=use_case,
        preparation=POWER_CONS_PREPARATION,
        settings=RuntimeSettings(project_root=tmp_path),
    )
    result = pd.read_parquet(tmp_path / "data" / "prepared").drop(
        columns=["year", "month"]
    )
    assert list(result.columns) == [
        series_column,
        time_column,
        target_column,
        "temperature",
        "wind_speed",
    ]
    assert result.groupby(series_column)[target_column].apply(list).to_dict() == {
        "zone_1": [1, 2, 3, 4],
        "zone_2": [5, 6, 7, 8],
        "zone_3": [9, 10, 11, 12],
    }
    for zone in ("zone_1", "zone_2", "zone_3"):
        features = result.loc[result[series_column] == zone]
        assert features["temperature"].tolist() == [1, 2, 3, 4]
        assert features["wind_speed"].tolist() == [5, 6, 7, 8]
