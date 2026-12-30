"""Tests for configurable UCI forecasting preparation."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import BaseModel, ValidationError

from mlkit.config.settings import RuntimeSettings
from mlkit.forecasting import preparation as forecast_preparation
from mlkit.forecasting.preparation import UCIForecastingPreparation
from mlkit.forecasting.preparation_pipeline import (
    _audit,
    prepare_forecast_frame,
    prepare_uci_forecasting_snapshot,
)
from mlkit.use_cases import ForecastingUseCase

pytestmark = pytest.mark.unit


class Weather(BaseModel):
    temperature: float
    rain: float


class Rain(BaseModel):
    rain: float


class EncodedFeatures(BaseModel):
    temperature: float
    category_a: int
    category_b: int
    active: int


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
    path: Path,
    case: ForecastingUseCase,
    spec: UCIForecastingPreparation,
    *,
    max_target_gap: int | None = None,
) -> pd.DataFrame:
    prepare_uci_forecasting_snapshot(
        snapshot_dir=path,
        dataset_name="test/prepared",
        use_case=case,
        preparation=spec,
        max_target_gap=max_target_gap,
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
    assert "imputation" not in audit
    targets.loc[1, "Volume"] = 4
    targets.to_parquet(tmp_path / "targets.parquet")
    with pytest.raises(ValueError, match="conflicting"):
        _prepare(tmp_path, _case(), _spec())


def test_imputation_fills_only_complete_eligible_target_gaps(tmp_path: Path) -> None:
    hours = [0, 1, 3, 3, 4, 4, 8, 9, 10]
    pd.DataFrame(
        {
            "time": [f"2020-01-01 {hour:02d}:00" for hour in hours],
            "temp": [0, 100, 300, 300, 400, 400, 800, 900, 1000],
            "rain": [0, None, 30, 30, 40, 40, 80, 90, 100],
        }
    ).to_parquet(tmp_path / "features.parquet")
    pd.DataFrame(
        {
            "volume": [None, 10, None, 20, 40, 40, 80, None, None],
            "other": [0, 1, 3, 3, 4, 4, 8, 9, 10],
        }
    ).to_parquet(tmp_path / "targets.parquet")
    spec = replace(_spec(), target_series={"volume": "station_a", "other": "station_b"})
    frame = _prepare(tmp_path, _case(), spec, max_target_gap=2)
    audit = json.loads((tmp_path / "data/test/prepared.audit.json").read_text())

    assert list(frame.columns) == ["station", "time", "count", "temperature", "rain"]
    station_a = frame.loc[frame["station"] == "station_a"].set_index("time")
    station_b = frame.loc[frame["station"] == "station_b"].set_index("time")
    base = pd.Timestamp("2020-01-01")
    assert pd.isna(station_a.loc[base, "count"])
    assert station_a.loc[base + pd.Timedelta(hours=2), "count"] == 10
    assert station_a.loc[base + pd.Timedelta(hours=3), "count"] == 10
    assert station_a.loc[base + pd.Timedelta(hours=3), "temperature"] == 300
    assert station_a.loc[base + pd.Timedelta(hours=9), "count"] == 80
    assert station_a.loc[base + pd.Timedelta(hours=10), "count"] == 80
    assert base + pd.Timedelta(hours=5) not in station_a.index
    assert station_a.loc[base + pd.Timedelta(hours=2), "temperature"] == 100
    assert pd.isna(station_a.loc[base + pd.Timedelta(hours=2), "rain"])
    assert station_b.loc[base + pd.Timedelta(hours=2), "count"] == 1
    assert audit["removed_rows"] == 4
    assert audit["imputation"] == {
        "strategy": "forward_fill",
        "max_target_gap": 2,
        "series": {
            "station_a": {
                "inserted_timestamps": 1,
                "filled_targets": 4,
                "filled_features": {"temperature": 1, "rain": 0},
            },
            "station_b": {
                "inserted_timestamps": 1,
                "filled_targets": 1,
                "filled_features": {"temperature": 1, "rain": 0},
            },
        },
    }
    assert audit["after"]["series"]["station_a"]["missing_timestamps"] == 3
    with pytest.raises(ValueError, match="nulls"):
        _case().validate(frame.loc[frame["station"] == "station_a"])


def test_imputation_does_not_partially_fill_long_trailing_gap(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "time": [f"2020-01-01 {hour:02d}:00" for hour in range(4)],
            "temp": [1, 2, 3, 4],
            "rain": [1, 2, 3, 4],
        }
    ).to_parquet(tmp_path / "features.parquet")
    pd.DataFrame({"volume": [5, None, None, None]}).to_parquet(
        tmp_path / "targets.parquet"
    )
    frame = _prepare(tmp_path, _case(), _spec(), max_target_gap=2)
    assert frame["count"].isna().tolist() == [False, True, True, True]
    audit = json.loads((tmp_path / "data/test/prepared.audit.json").read_text())
    assert audit["imputation"]["series"]["station_a"]["filled_targets"] == 0


@pytest.mark.parametrize("max_target_gap", [0, -1, True, 1.5, "2"])
def test_imputation_rejects_invalid_limit(
    tmp_path: Path, max_target_gap: object
) -> None:
    with pytest.raises(ValidationError, match="max_target_gap"):
        prepare_forecast_frame(
            tmp_path, _case(), _spec(), max_target_gap=max_target_gap
        )


@pytest.mark.parametrize(
    ("offsets", "values", "expected"),
    [
        ([0, 10, 20], [1, 2, 3], []),
        ([0, 30], [1, 2], []),
        (
            [0, 10, 30, 40, 50, 70],
            [None, None, None, 4, None, 7],
            [
                {
                    "start": "2020-01-01T00:00:00",
                    "end": "2020-01-01T00:30:00",
                    "length": 4,
                }
            ],
        ),
        (
            [0, 20],
            [None, None],
            [
                {
                    "start": "2020-01-01T00:00:00",
                    "end": "2020-01-01T00:20:00",
                    "length": 3,
                }
            ],
        ),
        ([0, 10], [1, None], []),
        ([0, 5, 20], [1, None, 2], []),
        ([5, 15], [None, None], []),
    ],
)
def test_target_gap_windows(
    offsets: list[int],
    values: list[int | None],
    expected: list[dict[str, str | int]],
) -> None:
    case = replace(_case(), frequency="10min", dynamic_features=None)
    frame = pd.DataFrame(
        {
            "station": "station_a",
            "time": pd.Timestamp("2020-01-01") + pd.to_timedelta(offsets, unit="min"),
            "count": values,
        }
    )
    audit = _audit(frame, case, pd.Timestamp("1970-01-01"))
    assert audit["series"]["station_a"]["target_gaps"] == expected


def test_target_gap_summary_threshold_and_totals() -> None:
    case = replace(_case(), frequency="10min", dynamic_features=None)
    offsets = [0, 2, 5, 9, 14, 16, 21]
    frame = pd.DataFrame(
        {
            "station": "station_a",
            "time": pd.Timestamp("2020-01-01")
            + pd.to_timedelta([offset * 10 for offset in offsets], unit="min"),
            "count": 1,
        }
    )
    series = _audit(frame, case, pd.Timestamp("1970-01-01"))["series"]["station_a"]
    assert series["target_gap_summary"] == {
        "horizon": 2,
        "short": {"count": 3, "total_steps": 4, "max_length": 2},
        "long": {"count": 3, "total_steps": 11, "max_length": 4},
    }
    assert series["target_gaps"] == [
        {"start": "2020-01-01T01:00:00", "end": "2020-01-01T01:20:00", "length": 3},
        {"start": "2020-01-01T01:40:00", "end": "2020-01-01T02:10:00", "length": 4},
        {"start": "2020-01-01T02:50:00", "end": "2020-01-01T03:20:00", "length": 4},
    ]


@pytest.mark.parametrize(
    ("offsets", "long_count", "long_steps"),
    [([0, 10, 20], 0, 0), ([0, 40], 1, 3), ([5, 15], 0, 0)],
)
def test_target_gap_summary_empty_categories(
    offsets: list[int], long_count: int, long_steps: int
) -> None:
    case = replace(_case(), frequency="10min", dynamic_features=None)
    frame = pd.DataFrame(
        {
            "station": "station_a",
            "time": pd.Timestamp("2020-01-01") + pd.to_timedelta(offsets, unit="min"),
            "count": 1,
        }
    )
    series = _audit(frame, case, pd.Timestamp("1970-01-01"))["series"]["station_a"]
    assert series["target_gap_summary"] == {
        "horizon": 2,
        "short": {"count": 0, "total_steps": 0, "max_length": 0},
        "long": {
            "count": long_count,
            "total_steps": long_steps,
            "max_length": long_steps,
        },
    }


def test_target_gap_windows_in_persisted_audit(tmp_path: Path) -> None:
    features = pd.DataFrame(
        {
            "time": [
                "2020-01-01 04:00",
                "2020-01-01 00:00",
                "2020-01-01 02:00",
                "2020-01-01 02:00",
                "2020-01-01 05:00",
                "2020-01-01 07:00",
            ]
        }
    )
    targets = pd.DataFrame(
        {
            "volume": [4, None, None, 2, None, 7],
            "other": [4, 0, 2, 2, 5, 7],
        }
    )
    features.to_parquet(tmp_path / "features.parquet")
    targets.to_parquet(tmp_path / "targets.parquet")
    case = replace(_case(), dynamic_features=None)
    spec = replace(
        _spec(),
        target_series={"volume": "station_a", "other": "station_b"},
        dynamic_features={},
        feature_aggregation={},
    )
    frame = _prepare(tmp_path, case, spec)
    audit = json.loads((tmp_path / "data/test/prepared.audit.json").read_text())

    for stage in ("before", "after"):
        assert audit[stage]["series"]["station_a"]["target_gaps"] == [
            {"start": "2020-01-01T00:00:00", "end": "2020-01-01T03:00:00", "length": 4}
        ]
        assert audit[stage]["series"]["station_a"]["target_gap_summary"] == {
            "horizon": 2,
            "short": {"count": 1, "total_steps": 2, "max_length": 2},
            "long": {"count": 1, "total_steps": 4, "max_length": 4},
        }
        assert audit[stage]["series"]["station_b"]["target_gaps"] == []
        assert audit[stage]["series"]["station_b"]["target_gap_summary"] == {
            "horizon": 2,
            "short": {"count": 3, "total_steps": 3, "max_length": 1},
            "long": {"count": 0, "total_steps": 0, "max_length": 0},
        }
        assert audit[stage]["series"]["station_a"]["missing_timestamps"] == 3
    assert audit["before"]["series"]["station_a"]["missing_values"]["count"] == 3
    assert audit["after"]["series"]["station_a"]["missing_values"]["count"] == 3
    assert len(frame) == 10
    assert frame.loc[frame["station"] == "station_a", "count"].isna().sum() == 3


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


def test_target_can_be_selected_only_from_declared_feature_table(
    tmp_path: Path,
) -> None:
    pd.DataFrame(
        {"time": ["2020-01-01 01:00", "2020-01-01 00:00"], "volume": [2, 1]}
    ).to_parquet(tmp_path / "features.parquet")
    pd.DataFrame({"label": ["a", "b"]}).to_parquet(tmp_path / "targets.parquet")
    pd.DataFrame({"identifier": [10, 11]}).to_parquet(tmp_path / "ids.parquet")
    case = replace(_case(), dynamic_features=None)
    spec = replace(
        _spec(),
        target_source="features",
        dynamic_features={},
        duplicates="reject",
        feature_aggregation={},
    )
    frame = _prepare(tmp_path, case, spec)
    assert list(frame.columns) == ["station", "time", "count"]
    assert frame["count"].tolist() == [1, 2]
    with pytest.raises(ValueError, match="missing configured target"):
        _prepare(tmp_path, case, replace(spec, target_source="targets"))
    with pytest.raises(ValueError, match="missing configured target"):
        _prepare(tmp_path, case, replace(spec, target_series={"identifier": "x"}))
    pd.DataFrame({"label": ["a"]}).to_parquet(tmp_path / "targets.parquet")
    with pytest.raises(ValueError, match="aligned"):
        _prepare(tmp_path, case, spec)


def test_feature_target_source_rejects_ambiguous_mappings() -> None:
    with pytest.raises(ValueError, match="Target source"):
        replace(_spec(), target_source="ids")
    with pytest.raises(ValueError, match="must differ"):
        replace(_spec(), target_source="features", target_series={"time": "a"})
    with pytest.raises(ValueError, match="must differ"):
        replace(_spec(), target_source="features", target_series={"temp": "a"})


def _encoded_snapshot(path: Path) -> None:
    pd.DataFrame(
        {
            "date": ["02/01/2020", "01/01/2020"],
            "hour": [0, 23],
            "volume": [0, 4],
            "temp": [2, 1],
            "category": ["b", "a"],
        }
    ).to_parquet(path / "features.parquet")
    pd.DataFrame({"status": ["no", "yes"]}).to_parquet(path / "targets.parquet")


def _encoded_spec() -> UCIForecastingPreparation:
    return UCIForecastingPreparation(
        use_case="sample",
        time_column="date",
        time_format="%d/%m/%Y",
        hour_column="hour",
        target_series={"volume": "station_a"},
        target_source="features",
        dynamic_features={"temp": "temperature"},
        target_feature_columns=("status",),
        categorical_features={
            "category": {"a": "category_a", "b": "category_b"},
            "status": {"yes": "active", "no": None},
        },
    )


def test_date_hour_and_explicit_categorical_target_feature(tmp_path: Path) -> None:
    _encoded_snapshot(tmp_path)
    case = replace(_case(), dynamic_features=EncodedFeatures)
    frame = _prepare(tmp_path, case, _encoded_spec())
    assert frame["time"].tolist() == [
        pd.Timestamp("2020-01-01 23:00"),
        pd.Timestamp("2020-01-02 00:00"),
    ]
    assert frame["count"].tolist() == [4, 0]
    assert frame[["category_a", "category_b", "active"]].values.tolist() == [
        [1, 0, 1],
        [0, 1, 0],
    ]


@pytest.mark.parametrize("hour", [-1, 24, 1.5, None, float("inf")])
def test_date_hour_rejects_invalid_hour(tmp_path: Path, hour: float | None) -> None:
    _encoded_snapshot(tmp_path)
    path = tmp_path / "features.parquet"
    features = pd.read_parquet(path)
    features["hour"] = features["hour"].astype(float)
    features.loc[0, "hour"] = hour
    features.to_parquet(path)
    with pytest.raises(ValueError, match="integer hours"):
        _prepare(
            tmp_path,
            replace(_case(), dynamic_features=EncodedFeatures),
            _encoded_spec(),
        )


def test_categories_reject_unknown_and_preserve_missing(tmp_path: Path) -> None:
    _encoded_snapshot(tmp_path)
    case = replace(_case(), dynamic_features=EncodedFeatures)
    path = tmp_path / "targets.parquet"
    targets = pd.read_parquet(path)
    targets.loc[0, "status"] = None
    targets.to_parquet(path)
    frame = _prepare(tmp_path, case, _encoded_spec())
    assert pd.isna(
        frame.loc[frame["time"] == pd.Timestamp("2020-01-02"), "active"]
    ).all()
    targets.loc[0, "status"] = "unknown"
    targets.to_parquet(path)
    with pytest.raises(ValueError, match="Unknown category"):
        _prepare(tmp_path, case, _encoded_spec())


def test_categorical_spec_rejects_collisions_and_leakage() -> None:
    spec = _encoded_spec()
    with pytest.raises(ValueError, match="output names"):
        replace(spec, categorical_features={"category": {"a": "temperature"}})
    with pytest.raises(ValueError, match="distinct dynamic sources"):
        replace(spec, target_feature_columns=("missing",))
    with pytest.raises(ValueError, match="must differ"):
        replace(spec, dynamic_features={"volume": "temperature"})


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
