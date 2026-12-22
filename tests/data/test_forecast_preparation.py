"""Tests for configurable UCI forecasting preparation."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import BaseModel

from mlkit.config.settings import RuntimeSettings
from mlkit.data import forecast_preparation
from mlkit.data.forecast_preparation import UCIForecastingPreparation
from mlkit.data.uci import prepare_uci_forecasting_snapshot
from mlkit.use_cases import ForecastingUseCase

pytestmark = pytest.mark.unit


class Weather(BaseModel):
    temperature: float
    rain: float


class Rain(BaseModel):
    rain: float


def _case() -> ForecastingUseCase:
    return ForecastingUseCase(
        name="sample",
        description=None,
        series_column="station",
        time_column="time",
        target_column="count",
        frequency="h",
        horizon=2,
        dynamic_features=Weather,
        target_type="count",
    )


def _spec() -> UCIForecastingPreparation:
    return UCIForecastingPreparation(
        use_case="sample",
        time_column="time",
        time_format="%Y-%m-%d %H:%M",
        target_series={"volume": "station_a"},
        dynamic_features={"temp": "temperature", "rain": "rain"},
        duplicates="aggregate",
        feature_aggregation={"temperature": "mean", "rain": "first"},
    )


def _prepare(
    path: Path, case: ForecastingUseCase, spec: UCIForecastingPreparation
) -> pd.DataFrame:
    prepare_uci_forecasting_snapshot(
        snapshot_dir=path,
        dataset_name="test/prepared",
        use_case=case,
        preparation=spec,
        settings=RuntimeSettings(project_root=path),
    )
    return pd.read_parquet(path / "data/test/prepared").drop(columns=["year", "month"])


def test_aggregation_validates_and_preserves_missing_values(tmp_path: Path) -> None:
    features = pd.DataFrame(
        {
            "Time": ["2020-01-01 00:00", "2020-01-01 00:00", "2020-01-01 02:00"],
            "Temp": [2.0, 4.0, None],
            "Rain": [1.0, 1.0, 2.0],
        }
    )
    targets = pd.DataFrame({"Volume": [3, 3, 4]})
    features.to_parquet(tmp_path / "features.parquet")
    targets.to_parquet(tmp_path / "targets.parquet")
    frame = _prepare(tmp_path, _case(), _spec())
    assert frame["temperature"].iloc[0] == 3
    assert pd.isna(frame["temperature"].iloc[1])
    audit = json.loads((tmp_path / "data/test/prepared.audit.json").read_text())
    assert audit["before"]["series"]["station_a"]["duplicate_timestamps"] == 1
    assert audit["after"]["series"]["station_a"]["missing_timestamps"] == 1
    assert audit["removed_rows"] == 1
    targets.loc[1, "Volume"] = 4
    targets.to_parquet(tmp_path / "targets.parquet")
    with pytest.raises(ValueError, match="conflicting"):
        _prepare(tmp_path, _case(), _spec())


def test_feature_set_changes_and_exact_deduplication(tmp_path: Path) -> None:
    features = pd.DataFrame(
        {"time": ["2020-01-01 00:00"] * 2, "temp": [2.0, 2.0], "rain": [1.0, 1.0]}
    )
    features.to_parquet(tmp_path / "features.parquet")
    pd.DataFrame({"volume": [3, 3]}).to_parquet(tmp_path / "targets.parquet")
    case = replace(_case(), dynamic_features=None)
    spec = replace(
        _spec(), dynamic_features={}, duplicates="exact", feature_aggregation={}
    )
    frame = _prepare(tmp_path, case, spec)
    assert list(frame.columns) == ["station", "time", "count"]
    assert len(frame) == 1
    rain_case = replace(_case(), dynamic_features=Rain)
    rain_spec = replace(
        _spec(), dynamic_features={"rain": "rain"}, feature_aggregation={"rain": "mean"}
    )
    assert _prepare(tmp_path, rain_case, rain_spec)["rain"].tolist() == [1.0]
    with pytest.raises(ValueError, match="must match"):
        _prepare(tmp_path, _case(), spec)
    with pytest.raises(ValueError, match="aggregation rule"):
        replace(_spec(), feature_aggregation={"rain": "mean"})


def test_off_grid_and_normalization_collisions_rejected(tmp_path: Path) -> None:
    targets = pd.DataFrame({"volume": [3]})
    targets.to_parquet(tmp_path / "targets.parquet")
    features = pd.DataFrame({"time": ["2020-01-01 00:30"], "temp": [1], "rain": [1]})
    features.to_parquet(tmp_path / "features.parquet")
    with pytest.raises(ValueError, match="off-grid"):
        _prepare(tmp_path, _case(), _spec())
    features["Temp"] = 2
    features.to_parquet(tmp_path / "features.parquet")
    with pytest.raises(ValueError, match="unique"):
        _prepare(tmp_path, _case(), _spec())


def test_optional_ids_and_explicit_target_mapping(tmp_path: Path) -> None:
    pd.DataFrame({"temp": [1], "rain": [2]}).to_parquet(tmp_path / "features.parquet")
    pd.DataFrame({"Time": ["2020-01-01 00:00"]}).to_parquet(tmp_path / "ids.parquet")
    pd.DataFrame({"other": [9], "volume": [3]}).to_parquet(tmp_path / "targets.parquet")
    frame = _prepare(
        tmp_path, _case(), replace(_spec(), target_series={"volume": "station_a"})
    )
    assert frame["station"].tolist() == ["station_a"]
    assert frame["count"].tolist() == [3]


def test_reprepare_replaces_old_partitions(tmp_path: Path) -> None:
    features = pd.DataFrame({"time": ["2020-01-01 00:00"], "temp": [1], "rain": [1]})
    pd.DataFrame({"volume": [3]}).to_parquet(tmp_path / "targets.parquet")
    features.to_parquet(tmp_path / "features.parquet")
    _prepare(tmp_path, _case(), _spec())
    features["time"] = "2020-02-01 00:00"
    features.to_parquet(tmp_path / "features.parquet")
    frame = _prepare(tmp_path, _case(), _spec())
    assert len(frame) == 1
    assert frame["time"].iloc[0] == pd.Timestamp("2020-02-01")
    assert not (tmp_path / "data/test/prepared/year=2020/month=1").exists()


def test_spec_discovery_rejects_missing_duplicate_and_wrong_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _spec()
    point = SimpleNamespace(name="sample", load=lambda: spec)
    monkeypatch.setattr(forecast_preparation, "entry_points", lambda *, group: [point])
    assert forecast_preparation.get_uci_forecasting_preparation("sample") == spec
    with pytest.raises(ValueError, match="Expected one"):
        forecast_preparation.get_uci_forecasting_preparation("unknown")
    monkeypatch.setattr(
        forecast_preparation, "entry_points", lambda *, group: [point, point]
    )
    with pytest.raises(ValueError, match="Expected one"):
        forecast_preparation.get_uci_forecasting_preparation("sample")
    point.load = lambda: replace(spec, use_case="other")
    monkeypatch.setattr(forecast_preparation, "entry_points", lambda *, group: [point])
    with pytest.raises(ValueError, match="Invalid"):
        forecast_preparation.get_uci_forecasting_preparation("sample")
