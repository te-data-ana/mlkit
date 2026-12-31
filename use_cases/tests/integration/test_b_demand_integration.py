"""Tests for Seoul bike demand preparation and forecasting."""

import json
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from _case_support import (
    b_demand_prepare as _prepare,
)
from _case_support import (
    b_demand_snapshot as _snapshot,
)
from dvc.repo import Repo
from mlforecast import MLForecast
from pydantic import ValidationError
from use_cases.b_demand import B_DEMAND_USE_CASE
from use_cases.b_demand.preparation import B_DEMAND_PREPARATION

from mlkit.config.settings import RuntimeSettings
from mlkit.forecasting.config import ForecastConfig, ForecastEarlyStoppingConfig
from mlkit.forecasting.oracle import prepare_oracle_future
from mlkit.forecasting.preparation import get_uci_forecasting_preparation
from mlkit.forecasting.training import predict_forecast, train_forecast
from mlkit.use_cases import get_forecasting_use_case

pytestmark = pytest.mark.usecase


@pytest.mark.integration
def test_oracle_and_train_predict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    times = _snapshot(tmp_path, periods=1800)
    history = _prepare(tmp_path)
    cutoff = times[-169]
    prepare_oracle_future(
        dataset_name="b_demand/prepared",
        output_path=tmp_path / "future.parquet",
        cutoff=cutoff.isoformat(),
        use_case=B_DEMAND_USE_CASE,
        settings=RuntimeSettings(project_root=tmp_path),
    )
    future = pd.read_parquet(tmp_path / "future.parquet")
    assert list(future.columns) == [
        "location",
        "date_time",
        *B_DEMAND_USE_CASE.dynamic_feature_columns,
    ]
    assert future.date_time.tolist() == times[-168:].tolist()
    root = Path(__file__).resolve().parents[3]
    config = ForecastConfig.model_validate(
        yaml.safe_load((root / "pipeline/b_demand/params.yaml").read_text())
    )
    train = history.loc[history.date_time <= cutoff]
    result = train_forecast(
        use_case=B_DEMAND_USE_CASE,
        df=train,
        model_alias="lgbm",
        model_params={"n_estimators": 5, "verbosity": -1},
        min_history=config.forecast.min_history,
        season_length=config.forecast.season_length,
        features=config.forecast.features,
        early_stopping=ForecastEarlyStoppingConfig(enabled=False),
        num_validation_windows=1,
        n_jobs=1,
    )
    kwargs = {
        "model": result.model,
        "use_case": B_DEMAND_USE_CASE,
        "features": result.features,
        "history_df": train,
        "min_history": config.forecast.min_history,
        "series_ids": result.series_ids,
        "fitted_cutoff": result.cutoff,
    }
    original_predict = MLForecast.predict
    captured: list[pd.DataFrame] = []

    def capture_future(
        model: MLForecast, *, h: int, new_df: pd.DataFrame, X_df: pd.DataFrame
    ) -> pd.DataFrame:
        captured.append(X_df.copy())
        return original_predict(model, h=h, new_df=new_df, X_df=X_df)

    monkeypatch.setattr(MLForecast, "predict", capture_future)
    changed = future.assign(temperature=future.temperature + 1)
    forecast = predict_forecast(**kwargs, future_df=changed)
    assert captured[0]["temperature"].tolist() == changed["temperature"].tolist()
    assert forecast.date_time.tolist() == times[-168:].tolist()
    assert np.isfinite(forecast.prediction).all()
    assert forecast.prediction.ge(0).all()
    with pytest.raises(ValueError, match="exactly the forecast horizon"):
        predict_forecast(**kwargs, future_df=future.iloc[:-1])
    with pytest.raises(ValidationError):
        predict_forecast(**kwargs, future_df=future.assign(humidity=101))
    with pytest.raises(ValidationError, match="Exactly one season"):
        predict_forecast(
            **kwargs,
            future_df=future.assign(
                season_winter=0, season_spring=0, season_summer=0, season_autumn=0
            ),
        )


@pytest.mark.integration
def test_preparation_preserves_sources_and_encodes_categories(tmp_path: Path) -> None:
    times = _snapshot(tmp_path, periods=4)
    frame = _prepare(tmp_path)
    assert list(frame.columns) == [
        "location",
        "date_time",
        "rented_bike_count",
        *B_DEMAND_USE_CASE.dynamic_feature_columns,
    ]
    assert frame["date_time"].tolist() == times.tolist()
    assert frame["location"].eq("seoul_bikes").all()
    assert frame["rented_bike_count"].tolist() == [0, 1, 2, 3]
    assert (
        frame[
            ["season_winter", "season_spring", "season_summer", "season_autumn"]
        ].values.tolist()
        == np.eye(4).tolist()
    )
    assert frame["holiday"].tolist() == [0, 1, 0, 1]
    assert frame["functioning_day"].tolist() == [0, 1, 0, 1]
    assert frame["temperature"].tolist() == [-5.0, -4.99, -4.98, -4.97]
    assert frame["wind_speed"].eq(2.0).all()
    assert frame["dew_point_temperature"].eq(-8.0).all()
    audit = json.loads((tmp_path / "data/b_demand/prepared.audit.json").read_text())
    assert audit["after"]["series"]["seoul_bikes"]["missing_timestamps"] == 0
    B_DEMAND_USE_CASE.validate(frame)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("Rented Bike Count", -1, "non-negative integers"),
        ("Humidity", 101, "less than or equal to 100"),
        ("Seasons", "unknown", "Unknown category"),
        ("Hour", 24, "integer hours"),
    ],
)
def test_invalid_source_rejected(
    tmp_path: Path, column: str, value: object, error: str
) -> None:
    _snapshot(tmp_path)
    path = tmp_path / "features.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, column] = value
    frame.to_parquet(path)
    with pytest.raises((ValueError, ValidationError), match=error):
        _prepare(tmp_path)


@pytest.mark.integration
def test_duplicate_timestamps_rejected(tmp_path: Path) -> None:
    _snapshot(tmp_path)
    for name in ("features", "targets"):
        path = tmp_path / f"{name}.parquet"
        frame = pd.read_parquet(path)
        pd.concat([frame, frame.iloc[[0]]], ignore_index=True).to_parquet(path)
    with pytest.raises(ValueError, match="duplicate"):
        _prepare(tmp_path)


@pytest.mark.dvc
@pytest.mark.integration
def test_registration_and_pipeline() -> None:
    assert get_forecasting_use_case("b_demand") == B_DEMAND_USE_CASE
    assert get_uci_forecasting_preparation("b_demand") == B_DEMAND_PREPARATION
    root = Path(__file__).resolve().parents[3]
    config = ForecastConfig.model_validate(
        yaml.safe_load((root / "pipeline/b_demand/params.yaml").read_text())
    )
    assert config.use_case == "b_demand"
    assert config.training.end == config.prediction.end
    with Repo(str(root)) as repo:
        stages = {
            stage.addressing: stage
            for stage in repo.index.stages
            if stage.addressing.startswith("pipeline/b_demand/")
        }
    prefix = "pipeline/b_demand/dvc.yaml:"
    assert set(stages) == {
        prefix + name for name in ("prepare", "oracle", "train", "predict")
    }
    args = shlex.split(stages[prefix + "prepare"].cmd)
    assert args[args.index("--dataset-id") + 1] == "560"
    assert "mlkit.forecasting.oracle" in stages[prefix + "oracle"].cmd
    assert "--future-covariates" in stages[prefix + "predict"].cmd
    assert all(
        str(out).startswith("data/b_demand/")
        for stage in stages.values()
        for out in stage.outs
    )
