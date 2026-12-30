"""Tests for traffic preparation and forecasting."""

import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from dvc.repo import Repo
from pydantic import ValidationError
from use_cases.traffic import TRAFFIC_USE_CASE
from use_cases.traffic.preparation import TRAFFIC_PREPARATION

from mlkit.config.forecasting import ForecastFeatures
from mlkit.config.settings import RuntimeSettings
from mlkit.forecasting.config import ForecastConfig
from mlkit.forecasting.oracle import prepare_oracle_future
from mlkit.forecasting.preparation_pipeline import prepare_uci_forecasting_snapshot
from mlkit.forecasting.tracking import _forecast_shap_inputs
from mlkit.forecasting.training import predict_forecast, train_forecast
from mlkit.use_cases import get_forecasting_use_case


def _snapshot(path: Path, *, gap: int = 0) -> pd.DatetimeIndex:
    times = pd.date_range("2018-01-01", periods=500, freq="h")
    frame = pd.DataFrame(
        {
            "date_time": times,
            "temp": 280.0,
            "clouds_all": 40.0,
            "traffic_volume": np.arange(len(times)),
        }
    )
    if gap:
        frame = frame.drop(index=range(10, 10 + gap))
    frame.drop(columns="traffic_volume").to_parquet(path / "features.parquet")
    frame[["traffic_volume"]].to_parquet(path / "targets.parquet")
    return times


def _prepare(
    path: Path, cutoff: pd.Timestamp, *, max_target_gap: int | None = None
) -> pd.DataFrame:
    settings = RuntimeSettings(project_root=path)
    prepare_uci_forecasting_snapshot(
        snapshot_dir=path,
        dataset_name="traffic/prepared",
        use_case=TRAFFIC_USE_CASE,
        preparation=TRAFFIC_PREPARATION,
        max_target_gap=max_target_gap,
        settings=settings,
    )
    prepare_oracle_future(
        dataset_name="traffic/prepared",
        output_path=path / "future.parquet",
        cutoff=cutoff.isoformat(),
        use_case=TRAFFIC_USE_CASE,
        settings=settings,
    )
    result = pd.read_parquet(path / "data/traffic/prepared").drop(
        columns=["year", "month"]
    )
    return result.sort_values("date_time").reset_index(drop=True)


@pytest.mark.usecase
@pytest.mark.integration
def test_traffic_oracle_stage_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    times = _snapshot(tmp_path)
    prepare_uci_forecasting_snapshot(
        snapshot_dir=tmp_path,
        dataset_name="traffic/prepared",
        use_case=TRAFFIC_USE_CASE,
        preparation=TRAFFIC_PREPARATION,
        settings=RuntimeSettings(project_root=tmp_path),
    )
    root = Path(__file__).resolve().parents[3]
    with Repo(str(root)) as repo:
        stage = next(
            stage
            for stage in repo.index.stages
            if stage.addressing == "pipeline/traffic/dvc.yaml:oracle"
        )
        args = shlex.split(stage.cmd)
    assert args[:4] == ["uv", "run", "python", "-m"]
    assert args[4] == "mlkit.forecasting.oracle"
    assert args[args.index("--use-case") + 1] == "traffic"
    output = tmp_path / "future.parquet"
    args[args.index("--future") + 1] = str(output)
    args[args.index("--cutoff") + 1] = times[300].isoformat()
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    subprocess.run([sys.executable, *args[3:]], check=True)
    future = pd.read_parquet(output)
    assert list(future.columns) == ["station", "date_time", "temp", "clouds_all"]
    assert len(future) == TRAFFIC_USE_CASE.horizon
    assert future["station"].eq("i94_westbound_301").all()
    assert future["date_time"].tolist() == times[301:469].tolist()
    assert future["temp"].eq(280.0).all()
    assert future["clouds_all"].eq(40.0).all()


@pytest.mark.usecase
@pytest.mark.integration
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


@pytest.mark.usecase
@pytest.mark.integration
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


@pytest.mark.usecase
@pytest.mark.unit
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


@pytest.mark.usecase
@pytest.mark.unit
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


@pytest.mark.usecase
@pytest.mark.unit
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


@pytest.mark.usecase
@pytest.mark.unit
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


@pytest.mark.usecase
@pytest.mark.unit
def test_missing_future_weather_is_rejected(tmp_path: Path) -> None:
    times = _snapshot(tmp_path)
    features = pd.read_parquet(tmp_path / "features.parquet")
    features.loc[301, "temp"] = np.nan
    features.to_parquet(tmp_path / "features.parquet")
    with pytest.raises(ValueError, match="contain no nulls"):
        _prepare(tmp_path, times[300])


def _history() -> pd.DataFrame:
    count = 600
    return pd.DataFrame(
        {
            "station": "i94_westbound_301",
            "date_time": pd.date_range("2018-01-01", periods=count, freq="h"),
            "traffic_volume": np.arange(count) % 200,
            "temp": 280 + np.sin(np.arange(count) / 24),
            "clouds_all": np.arange(count) % 100,
        }
    )


@pytest.mark.usecase
@pytest.mark.integration
def test_train_predict_with_future_weather() -> None:
    case = TRAFFIC_USE_CASE
    history = _history()
    kwargs = {
        "use_case": case,
        "df": history,
        "model_alias": "linreg",
        "min_history": 24,
        "season_length": 24,
        "features": ForecastFeatures(lags=[1, 24]),
        "num_validation_windows": 1,
    }
    result = train_forecast(**kwargs)
    altered = history.copy()
    altered.loc[altered.index[-10], "traffic_volume"] += 100000
    alternate_result = train_forecast(**{**kwargs, "df": altered})
    pd.testing.assert_series_equal(
        result.predictions["prediction"], alternate_result.predictions["prediction"]
    )
    future = pd.DataFrame(
        {
            "station": "i94_westbound_301",
            "date_time": pd.date_range(
                history.date_time.iloc[-1] + pd.Timedelta(hours=1),
                periods=168,
                freq="h",
            ),
            "temp": 280.0,
            "clouds_all": 40.0,
        }
    )
    predict_args = {
        "model": result.model,
        "use_case": case,
        "features": result.features,
        "history_df": history,
        "min_history": 24,
        "series_ids": result.series_ids,
        "fitted_cutoff": result.cutoff,
    }
    prediction = predict_forecast(**predict_args, future_df=future)
    assert len(prediction) == 168
    assert np.isfinite(prediction.prediction).all()
    assert prediction.prediction.ge(0).all()
    _, features = _forecast_shap_inputs(result, history, case)
    assert {"temp", "clouds_all"}.issubset(features.columns)
    warmer = predict_forecast(**predict_args, future_df=future.assign(temp=300.0))
    assert not np.allclose(prediction.prediction, warmer.prediction)
    with pytest.raises(ValueError, match="exactly the forecast horizon"):
        predict_forecast(**predict_args, future_df=future.iloc[:-1])
    with pytest.raises(ValueError, match="exactly"):
        predict_forecast(**predict_args, future_df=future.assign(traffic_volume=1))
    with pytest.raises(ValidationError, match="less than or equal to 100"):
        predict_forecast(**predict_args, future_df=future.assign(clouds_all=101))


@pytest.mark.usecase
@pytest.mark.unit
def test_registration_and_configuration() -> None:
    assert get_forecasting_use_case("traffic") == TRAFFIC_USE_CASE
    root = Path(__file__).resolve().parents[3]
    config = ForecastConfig.model_validate(
        yaml.safe_load((root / "pipeline/traffic/params.yaml").read_text())
    )
    assert config.use_case == "traffic"
    assert config.forecast.season_length == 168
    assert config.preparation.max_target_gap == 12
    with Repo(str(root)) as repo:
        stages = {stage.addressing: stage for stage in repo.index.stages}
        prefix = "pipeline/traffic/dvc.yaml:"
        assert "--dataset-id 492" in stages[prefix + "prepare"].cmd
        assert "--max-target-gap 12" in stages[prefix + "prepare"].cmd
        assert "--future-covariates" in stages[prefix + "predict"].cmd
        assert "mlkit.forecasting.oracle" in stages[prefix + "oracle"].cmd
    dvc = yaml.safe_load((root / "pipeline/traffic/dvc.yaml").read_text())
    assert (
        "preparation.max_target_gap"
        in dvc["stages"]["prepare"]["params"][0]["pipeline/traffic/params.yaml"]
    )


@pytest.mark.usecase
@pytest.mark.unit
def test_negative_predictions_are_clipped_and_nonfinite_rejected() -> None:
    history = _history()
    cutoff = history.date_time.iloc[-1]
    future = pd.DataFrame(
        {
            "station": "i94_westbound_301",
            "date_time": pd.date_range(
                cutoff + pd.Timedelta(hours=1), periods=168, freq="h"
            ),
            "temp": 280.0,
            "clouds_all": 40.0,
        }
    )

    class Model:
        ts = SimpleNamespace(lag_transforms={}, target_transforms=[])
        value = -1.0

        def predict(
            self, *, h: int, new_df: pd.DataFrame, X_df: pd.DataFrame
        ) -> pd.DataFrame:
            return X_df[["station", "date_time"]].assign(forecast=self.value)

    model = Model()
    args = {
        "model": model,
        "use_case": TRAFFIC_USE_CASE,
        "features": ForecastFeatures(),
        "history_df": history,
        "min_history": 24,
        "series_ids": ("i94_westbound_301",),
        "fitted_cutoff": cutoff,
        "future_df": future,
    }
    assert predict_forecast(**args).prediction.eq(0).all()
    model.value = -np.inf
    with pytest.raises(ValueError, match="non-finite"):
        predict_forecast(**args)
