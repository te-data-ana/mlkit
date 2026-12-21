"""Tests for traffic preparation and forecasting."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from dvc.repo import Repo
from use_cases.traffic import TRAFFIC_USE_CASE
from use_cases.traffic.prepare import prepare_traffic

from mlkit.config.forecasting import ForecastFeatures
from mlkit.config.schemas import ForecastConfig, TuningConfig
from mlkit.config.settings import RuntimeSettings
from mlkit.tracking.forecasting import _forecast_shap_inputs
from mlkit.training.forecasting import predict_forecast, train_forecast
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


def _prepare(path: Path, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    prepare_traffic(
        path,
        "traffic/prepared",
        path / "observations.parquet",
        path / "future.parquet",
        cutoff.isoformat(),
        settings=RuntimeSettings(project_root=path),
    )
    result = pd.read_parquet(path / "data/traffic/prepared")
    return result.sort_values("date_time"), pd.read_parquet(
        path / "observations.parquet"
    )


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize("gap,expected_start", [(168, 0), (169, 179)])
def test_gap_limit_and_causal_imputation(
    tmp_path: Path, gap: int, expected_start: int
) -> None:
    times = _snapshot(tmp_path, gap=gap)
    result, flags = _prepare(tmp_path, times[300])
    assert result.date_time.iloc[0] == times[expected_start]
    assert not result.date_time.duplicated().any()
    if gap == 168:
        assert result.loc[result.date_time == times[10], "traffic_volume"].item() == 9
        assert not flags.loc[flags.date_time == times[10], "target_observed"].item()
    assert len(pd.read_parquet(tmp_path / "future.parquet")) == 168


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
    result, _ = _prepare(tmp_path, times[300])
    assert result.loc[result.date_time == times[20], "temp"].item() == 290.0
    targets = pd.read_parquet(tmp_path / "targets.parquet")
    targets.iloc[-1, 0] += 1
    targets.to_parquet(tmp_path / "targets.parquet")
    with pytest.raises(ValueError, match="conflicting counts"):
        _prepare(tmp_path, times[300])


@pytest.mark.usecase
@pytest.mark.unit
def test_temperature_and_invalid_counts(tmp_path: Path) -> None:
    times = _snapshot(tmp_path)
    features = pd.read_parquet(tmp_path / "features.parquet")
    features.loc[1, "temp"] = 0
    features.to_parquet(tmp_path / "features.parquet")
    result, _ = _prepare(tmp_path, times[300])
    assert result.loc[result.date_time == times[1], "temp"].item() == 280
    targets = pd.read_parquet(tmp_path / "targets.parquet")
    targets.loc[1, "traffic_volume"] = -1
    targets.to_parquet(tmp_path / "targets.parquet")
    with pytest.raises(ValueError, match="non-negative integers"):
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
def test_train_predict_with_future_weather_and_observed_windows() -> None:
    case = TRAFFIC_USE_CASE
    history = _history()
    flags = history[["station", "date_time"]].assign(target_observed=True)
    kwargs = {
        "use_case": case,
        "df": history,
        "model_alias": "linreg",
        "min_history": 24,
        "season_length": 24,
        "features": ForecastFeatures(lags=[1, 24]),
        "num_validation_windows": 1,
        "observations": flags,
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
    flags.loc[flags.index[-1], "target_observed"] = False
    with pytest.raises(ValueError, match="observed targets only"):
        train_forecast(**kwargs)
    flags.loc[flags.index[-1], "target_observed"] = True
    flags.loc[flags.index[-200], "target_observed"] = False
    with pytest.raises(ValueError, match="observed targets only"):
        train_forecast(
            **kwargs,
            tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
        )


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
    with Repo(str(root)) as repo:
        stages = {stage.addressing: stage for stage in repo.index.stages}
        prefix = "pipeline/traffic/dvc.yaml:"
        assert "--dataset-id 492" in stages[prefix + "prepare"].cmd
        assert "--observations" in stages[prefix + "train"].cmd
        assert "--future-covariates" in stages[prefix + "predict"].cmd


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
