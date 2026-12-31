"""Tests for steel-industry energy forecasting."""

import json
from pathlib import Path

import pandas as pd
import pytest
from use_cases.energy import ENERGY_USE_CASE
from use_cases.energy.preparation import ENERGY_PREPARATION

from mlkit.config.settings import RuntimeSettings
from mlkit.forecasting.preparation_pipeline import prepare_uci_forecasting_snapshot


def _snapshot(path: Path) -> None:
    pd.DataFrame(
        {
            "date": ["01/01/2018 00:30", "01/01/2018 00:00", "01/01/2018 00:15"],
            "Usage_kWh": [2.5, 0.0, 1.5],
            "NSM": [1800, 0, 900],
        }
    ).to_parquet(path / "features.parquet")
    pd.DataFrame({"Load_Type": ["Light_Load"] * 3}).to_parquet(path / "targets.parquet")


def _prepare(path: Path) -> pd.DataFrame:
    prepare_uci_forecasting_snapshot(
        snapshot_dir=path,
        dataset_name="energy/prepared",
        use_case=ENERGY_USE_CASE,
        preparation=ENERGY_PREPARATION,
        settings=RuntimeSettings(project_root=path),
    )
    return pd.read_parquet(path / "data/energy/prepared").drop(
        columns=["year", "month"]
    )


def test_preparation_selects_usage_feature_and_sorts_history(tmp_path: Path) -> None:
    _snapshot(tmp_path)
    frame = _prepare(tmp_path)
    assert list(frame.columns) == ["industry", "date_time", "usage_kwh"]
    assert frame["industry"].tolist() == ["steel_industry"] * 3
    assert frame["usage_kwh"].tolist() == [0.0, 1.5, 2.5]
    assert frame["date_time"].tolist() == list(
        pd.date_range("2018-01-01", periods=3, freq="15min")
    )
    audit = json.loads((tmp_path / "data/energy/prepared.audit.json").read_text())
    assert audit["before"]["series"]["steel_industry"]["out_of_order_rows"] == 1
    assert audit["after"]["series"]["steel_industry"]["missing_timestamps"] == 0
    ENERGY_USE_CASE.validate(frame)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("missing_target", "missing configured target"),
        ("negative", "non-negative"),
        ("bad_time", "doesn't match format"),
        ("duplicate", "duplicate"),
    ],
)
def test_invalid_source_is_rejected(tmp_path: Path, change: str, error: str) -> None:
    _snapshot(tmp_path)
    path = tmp_path / "features.parquet"
    features = pd.read_parquet(path)
    if change == "missing_target":
        features = features.drop(columns="Usage_kWh")
    elif change == "negative":
        features.loc[0, "Usage_kWh"] = -1.0
    elif change == "bad_time":
        features.loc[0, "date"] = "not a date"
    else:
        features.loc[0, "date"] = features.loc[1, "date"]
    features.to_parquet(path)
    with pytest.raises(ValueError, match=error):
        _prepare(tmp_path)
