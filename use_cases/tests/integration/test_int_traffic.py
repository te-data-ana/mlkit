"""Tests for traffic preparation and forecasting."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _case_support import (
    traffic_prepare as _prepare,
)
from _case_support import (
    traffic_snapshot as _snapshot,
)
from pydantic import ValidationError
from use_cases.traffic import TRAFFIC_USE_CASE

from mlkit.config.forecasting import ForecastFeatures
from mlkit.forecasting.training import train_forecast


def test_gaps_preserved_outside_selected_training_window(tmp_path: Path) -> None:
    times = _snapshot(tmp_path, gap=1)
    result = _prepare(tmp_path, times[300])
    assert result.date_time.iloc[0] == times[0]
    assert result.date_time.iloc[-1] == times[-1]
    assert times[10] not in set(result.date_time)
    assert not result.date_time.duplicated().any()
    assert len(pd.read_parquet(tmp_path / "future.parquet")) == 168
    selected = result.loc[result.date_time.between(times[11], times[300])]
    trained = train_forecast(
        use_case=TRAFFIC_USE_CASE,
        df=selected,
        model_alias="linreg",
        min_history=24,
        season_length=24,
        features=ForecastFeatures(lags=[1, 24]),
        num_validation_windows=1,
    )
    assert trained.cutoff == times[300]


def test_imputed_traffic_history_can_be_trained(tmp_path: Path) -> None:
    times = _snapshot(tmp_path, gap=1)
    result = _prepare(tmp_path, times[300], max_target_gap=1)
    inserted = result.loc[result["date_time"] == times[10]].iloc[0]
    assert inserted["traffic_volume"] == 9
    assert inserted["temp"] == 280.0
    assert inserted["clouds_all"] == 40.0
    selected = result.loc[result.date_time <= times[300]]
    trained = train_forecast(
        use_case=TRAFFIC_USE_CASE,
        df=selected,
        model_alias="linreg",
        min_history=24,
        season_length=24,
        features=ForecastFeatures(lags=[1, 24]),
        num_validation_windows=1,
    )
    assert trained.cutoff == times[300]


def test_duplicate_weather_and_conflicting_targets(tmp_path: Path) -> None:
    times = _snapshot(tmp_path)
    features = pd.read_parquet(tmp_path / "features.parquet")
    targets = pd.read_parquet(tmp_path / "targets.parquet")
    duplicate = features.iloc[[20]].copy()
    duplicate["temp"] = 300.0
    pd.concat([features, duplicate]).to_parquet(tmp_path / "features.parquet")
    pd.concat([targets, targets.iloc[[20]]]).to_parquet(tmp_path / "targets.parquet")
    result = _prepare(tmp_path, times[300])
    assert result.loc[result.date_time == times[20], "temp"].item() == 290.0
    targets = pd.read_parquet(tmp_path / "targets.parquet")
    targets.iloc[-1, 0] += 1
    targets.to_parquet(tmp_path / "targets.parquet")
    with pytest.raises(ValueError, match="conflicting targets"):
        _prepare(tmp_path, times[300])


def test_temperature_and_invalid_counts(tmp_path: Path) -> None:
    times = _snapshot(tmp_path)
    features = pd.read_parquet(tmp_path / "features.parquet")
    features.loc[1, "temp"] = 0
    features.to_parquet(tmp_path / "features.parquet")
    result = _prepare(tmp_path, times[300])
    assert result.loc[result.date_time == times[1], "temp"].item() == 0
    targets = pd.read_parquet(tmp_path / "targets.parquet")
    targets.loc[1, "traffic_volume"] = -1
    targets.to_parquet(tmp_path / "targets.parquet")
    with pytest.raises(ValueError, match="non-negative integers"):
        _prepare(tmp_path, times[300])


@pytest.mark.parametrize("column", ["traffic_volume", "temp", "clouds_all"])
def test_missing_values_survive_duplicate_aggregation(
    tmp_path: Path, column: str
) -> None:
    times = _snapshot(tmp_path)
    features = pd.read_parquet(tmp_path / "features.parquet")
    targets = pd.read_parquet(tmp_path / "targets.parquet")
    duplicate_features = features.iloc[[20]].copy()
    duplicate_targets = targets.iloc[[20]].copy().astype(float)
    if column == "traffic_volume":
        duplicate_targets[column] = np.nan
    else:
        duplicate_features[column] = np.nan
    pd.concat([features, duplicate_features]).to_parquet(tmp_path / "features.parquet")
    pd.concat([targets, duplicate_targets]).to_parquet(tmp_path / "targets.parquet")

    result = _prepare(tmp_path, times[300])
    assert pd.isna(result.loc[result.date_time == times[20], column].item())


@pytest.mark.parametrize("missing_temperature", [False, True])
def test_invalid_source_cloud_cover_is_rejected_before_aggregation(
    tmp_path: Path, missing_temperature: bool
) -> None:
    times = _snapshot(tmp_path)
    features = pd.read_parquet(tmp_path / "features.parquet")
    targets = pd.read_parquet(tmp_path / "targets.parquet")
    duplicate = features.iloc[[20]].copy()
    duplicate["clouds_all"] = 101.0
    if missing_temperature:
        duplicate["temp"] = np.nan
    pd.concat([features, duplicate]).to_parquet(tmp_path / "features.parquet")
    pd.concat([targets, targets.iloc[[20]]]).to_parquet(tmp_path / "targets.parquet")

    with pytest.raises(ValidationError, match="less than or equal to 100"):
        _prepare(tmp_path, times[300])


def test_missing_future_weather_is_rejected(tmp_path: Path) -> None:
    times = _snapshot(tmp_path)
    features = pd.read_parquet(tmp_path / "features.parquet")
    features.loc[301, "temp"] = np.nan
    features.to_parquet(tmp_path / "features.parquet")
    with pytest.raises(ValueError, match="contain no nulls"):
        _prepare(tmp_path, times[300])
