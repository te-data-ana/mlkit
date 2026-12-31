"""Tests for steel-industry energy forecasting."""

import json
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from dvc.repo import Repo
from use_cases.energy import ENERGY_USE_CASE
from use_cases.energy.preparation import ENERGY_PREPARATION

from mlkit.config.settings import RuntimeSettings
from mlkit.forecasting.config import ForecastConfig, ForecastEarlyStoppingConfig
from mlkit.forecasting.preparation import get_uci_forecasting_preparation
from mlkit.forecasting.preparation_pipeline import prepare_uci_forecasting_snapshot
from mlkit.forecasting.training import predict_forecast, train_forecast
from mlkit.use_cases import get_forecasting_use_case

pytestmark = pytest.mark.usecase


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


@pytest.mark.integration
def test_weekly_forecast_with_configured_features_and_transforms() -> None:
    root = Path(__file__).resolve().parents[3]
    config = ForecastConfig.model_validate(
        yaml.safe_load((root / "pipeline/energy/params.yaml").read_text())
    )
    case = ENERGY_USE_CASE
    count = config.forecast.min_history + case.horizon + 1
    steps = np.arange(count)
    history = pd.DataFrame(
        {
            "industry": "steel_industry",
            "date_time": pd.date_range("2018-01-01", periods=count, freq="15min"),
            "usage_kwh": 20 + 5 * np.sin(2 * np.pi * steps / 96),
        }
    )
    result = train_forecast(
        use_case=case,
        df=history,
        model_alias="lgbm",
        model_params={"n_estimators": 5, "verbosity": -1},
        min_history=config.forecast.min_history,
        season_length=config.forecast.season_length,
        features=config.forecast.features,
        early_stopping=ForecastEarlyStoppingConfig(enabled=False),
        num_validation_windows=1,
        n_jobs=1,
    )
    forecast = predict_forecast(
        model=result.model,
        use_case=case,
        features=result.features,
        history_df=history,
        min_history=config.forecast.min_history,
        series_ids=result.series_ids,
        fitted_cutoff=result.cutoff,
    )
    assert list(forecast.columns) == ["industry", "date_time", "prediction"]
    assert forecast["date_time"].tolist() == list(
        pd.date_range(
            history.date_time.iloc[-1] + pd.Timedelta(minutes=15),
            periods=672,
            freq="15min",
        )
    )
    assert np.isfinite(forecast["prediction"]).all()
    assert forecast["prediction"].ge(0).all()


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.dvc
@pytest.mark.integration
def test_registration_and_pipeline_configuration() -> None:
    assert get_forecasting_use_case("energy") == ENERGY_USE_CASE
    assert get_uci_forecasting_preparation("energy") == ENERGY_PREPARATION
    root = Path(__file__).resolve().parents[3]
    config = ForecastConfig.model_validate(
        yaml.safe_load((root / "pipeline/energy/params.yaml").read_text())
    )
    assert config.use_case == "energy"
    assert config.forecast.season_length == 672
    assert config.training.end == config.prediction.end
    with Repo(str(root)) as repo:
        stages = {
            stage.addressing: stage
            for stage in repo.index.stages
            if stage.addressing.startswith("pipeline/energy/")
        }
    assert set(stages) == {
        "pipeline/energy/dvc.yaml:prepare",
        "pipeline/energy/dvc.yaml:train",
        "pipeline/energy/dvc.yaml:predict",
    }
    prepare = shlex.split(stages["pipeline/energy/dvc.yaml:prepare"].cmd)
    assert prepare[prepare.index("--dataset-id") + 1] == "851"
    for stage in stages.values():
        assert "--future-covariates" not in stage.cmd
        assert all(str(out).startswith("data/energy/") for out in stage.outs)
