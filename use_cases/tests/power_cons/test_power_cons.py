"""Tests for preparing the Tetouan power consumption forecasting dataset."""

import pandas as pd
import pytest
from use_cases.power_cons import POWER_CONS_USE_CASE

from mlkit.data.uci import prepare_uci_forecasting_snapshot


@pytest.mark.usecase
@pytest.mark.unit
def test_prepare_reshapes_zone_targets_and_excludes_weather(tmp_path) -> None:
    use_case = POWER_CONS_USE_CASE
    series_column = use_case.series_column
    time_column = use_case.time_column
    target_column = use_case.target_column
    times = pd.date_range("2017-01-01", periods=4, freq="10min")
    pd.DataFrame(
        {"DateTime": times.strftime("%m/%d/%Y %H:%M"), "Temperature": [1, 2, 3, 4]}
    ).to_parquet(tmp_path / "features.parquet")
    pd.DataFrame(
        {
            "Zone 1 Power Consumption": [1, 2, 3, 4],
            "Zone 2 Power Consumption": [5, 6, 7, 8],
            "Zone 3 Power Consumption": [9, 10, 11, 12],
        }
    ).to_parquet(tmp_path / "targets.parquet")
    output = tmp_path / "prepared.parquet"
    prepare_uci_forecasting_snapshot(
        snapshot_dir=tmp_path,
        output_path=output,
        use_case=use_case,
    )
    result = pd.read_parquet(output)
    assert list(result.columns) == [series_column, time_column, target_column]
    assert result.groupby(series_column)[target_column].apply(list).to_dict() == {
        "zone_1": [1, 2, 3, 4],
        "zone_2": [5, 6, 7, 8],
        "zone_3": [9, 10, 11, 12],
    }
