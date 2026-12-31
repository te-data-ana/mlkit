"""Tests for preparing the Tetouan power consumption forecasting dataset."""

import pickle
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from dvc.repo import Repo
from use_cases.power_cons import POWER_CONS_USE_CASE
from use_cases.power_cons.preparation import POWER_CONS_PREPARATION

from mlkit.config.settings import RuntimeSettings
from mlkit.config.tuning import TuningConfig
from mlkit.forecasting.config import ForecastConfig
from mlkit.forecasting.preparation_pipeline import prepare_uci_forecasting_snapshot
from mlkit.forecasting.training import predict_forecast, train_forecast


@pytest.mark.usecase
@pytest.mark.integration
@pytest.mark.slow
def test_tuning_power_forecast_with_configured_transforms() -> None:
    case = POWER_CONS_USE_CASE
    config_path = (
        Path(__file__).resolve().parents[3] / "pipeline/power_cons/params.yaml"
    )
    config = ForecastConfig.model_validate(yaml.safe_load(config_path.read_text()))
    count = config.forecast.min_history + 1 + 4 * case.horizon
    times = pd.date_range("2020-01-01", periods=count, freq=case.frequency)
    history = pd.concat(
        [
            pd.DataFrame(
                {
                    case.series_column: zone,
                    case.time_column: times,
                    case.target_column: 100 + i + np.sin(np.arange(count) / 20),
                    "temperature": 15 + np.sin(np.arange(count) / 30),
                    "wind_speed": 2 + np.cos(np.arange(count) / 40),
                }
            )
            for i, zone in enumerate(("zone_1", "zone_2"))
        ],
        ignore_index=True,
    )
    result = train_forecast(
        use_case=case,
        df=history,
        model_alias=config.model.model_alias,
        model_params=config.model.model_params,
        n_jobs=config.training.n_jobs,
        min_history=config.forecast.min_history,
        season_length=config.forecast.season_length,
        features=config.forecast.features,
        num_validation_windows=2,
        step_size=case.horizon,
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
    )
    assert result.tuning is not None
    assert pd.Timestamp(result.tuning.cutoff) == result.predictions["origin"].min()
    assert np.isfinite(result.predictions["prediction"]).all()
    assert result.feature_config["target_transforms"][0]["name"] == "Differences"
    assert (
        result.model_config["learning_rate"]
        == result.tuning.best_params["learning_rate"]
    )


@pytest.mark.usecase
@pytest.mark.integration
def test_power_forecast_with_transforms() -> None:
    case = POWER_CONS_USE_CASE
    config_path = (
        Path(__file__).resolve().parents[3] / "pipeline/power_cons/params.yaml"
    )
    config = ForecastConfig.model_validate(yaml.safe_load(config_path.read_text()))
    transforms, _ = config.forecast.features.compile()
    assert {
        lag: [(type(t).__name__, t.window_size) for t in items]
        for lag, items in transforms["lag_transforms"].items()
    } == {
        1: [
            ("RollingMean", 6),
            ("RollingMean", 144),
            ("RollingMean", 1008),
            ("SeasonalRollingMean", 6),
        ],
        144: [("RollingMean", 6), ("RollingMean", 144)],
        288: [("RollingMean", 144)],
    }
    assert [type(t).__name__ for t in transforms["target_transforms"]] == [
        "Differences",
        "LocalStandardScaler",
    ]
    assert transforms["target_transforms"][0].differences == [1008]
    count = config.forecast.min_history + 1 + 2 * case.horizon
    times = pd.date_range("2020-01-01", periods=count, freq=case.frequency)
    history_df = pd.concat(
        [
            pd.DataFrame(
                {
                    case.series_column: zone,
                    case.time_column: times,
                    case.target_column: 100 + i + np.sin(np.arange(count) / 20),
                    "temperature": 15 + np.sin(np.arange(count) / 30),
                    "wind_speed": 2 + np.cos(np.arange(count) / 40),
                }
            )
            for i, zone in enumerate(("zone_1", "zone_2", "zone_3"))
        ],
        ignore_index=True,
    )
    result = train_forecast(
        use_case=case,
        df=history_df,
        model_alias="linreg",
        min_history=config.forecast.min_history,
        season_length=config.forecast.season_length,
        features=config.forecast.features,
        num_validation_windows=1,
    )
    observed_df = history_df.loc[history_df[case.time_column] <= result.cutoff]
    minimum_df = observed_df.groupby(case.series_column).tail(
        config.forecast.min_history
    )
    future_times = pd.date_range(
        observed_df[case.time_column].max() + pd.Timedelta(minutes=10),
        periods=case.horizon,
        freq=case.frequency,
    )
    future_df = pd.concat(
        [
            pd.DataFrame(
                {
                    case.series_column: zone,
                    case.time_column: future_times,
                    "temperature": 15.0,
                    "wind_speed": 2.0,
                }
            )
            for zone in result.series_ids
        ],
        ignore_index=True,
    )
    predictions = predict_forecast(
        model=result.model,
        use_case=case,
        features=result.features,
        history_df=minimum_df,
        min_history=config.forecast.min_history,
        series_ids=result.series_ids,
        fitted_cutoff=result.cutoff,
        future_df=future_df,
    )
    assert len(predictions) == 3 * case.horizon
    assert np.isfinite(predictions["prediction"]).all()
    with pytest.raises(ValueError, match="Future covariates are required"):
        predict_forecast(
            model=result.model,
            use_case=case,
            features=result.features,
            history_df=minimum_df,
            min_history=config.forecast.min_history,
            series_ids=result.series_ids,
            fitted_cutoff=result.cutoff,
        )
    with pytest.raises(ValueError, match="exactly the forecast horizon"):
        predict_forecast(
            model=result.model,
            use_case=case,
            features=result.features,
            history_df=minimum_df,
            min_history=config.forecast.min_history,
            series_ids=result.series_ids,
            fitted_cutoff=result.cutoff,
            future_df=future_df.iloc[:-1],
        )
    restored = pickle.loads(pickle.dumps(result.model))
    pd.testing.assert_frame_equal(
        predict_forecast(
            model=restored,
            use_case=case,
            features=result.features,
            history_df=minimum_df,
            min_history=config.forecast.min_history,
            series_ids=result.series_ids,
            fitted_cutoff=result.cutoff,
            future_df=future_df,
        ),
        predictions,
    )
    with pytest.raises(ValueError, match="insufficient history"):
        predict_forecast(
            model=result.model,
            use_case=case,
            features=result.features,
            history_df=minimum_df.groupby(case.series_column).tail(
                config.forecast.min_history - 1
            ),
            min_history=config.forecast.min_history,
            series_ids=result.series_ids,
            fitted_cutoff=result.cutoff,
            future_df=future_df,
        )


@pytest.mark.usecase
@pytest.mark.integration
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


@pytest.mark.dvc
@pytest.mark.usecase
@pytest.mark.integration
def test_pipeline_tracks_experiment_settings_and_metrics() -> None:
    root = Path(__file__).resolve().parents[3]
    params = yaml.safe_load((root / "pipeline/power_cons/params.yaml").read_text())
    with Repo(str(root)) as repo:
        stages = {stage.addressing: stage for stage in repo.index.stages}
        prefix = "pipeline/power_cons/dvc.yaml:"
        prepare = stages[prefix + "prepare"]
        oracle = stages[prefix + "oracle"]
        train = stages[prefix + "train"]
        predict = stages[prefix + "predict"]
        args = shlex.split(prepare.cmd)
        assert args[args.index("--dataset-id") + 1] == str(params["dataset_id"])
        assert args[args.index("--use-case") + 1] == params["use_case"]
        for stage, expected in (
            (prepare, {"use_case", "dataset_id"}),
            (oracle, {"use_case", "training.end"}),
            (
                train,
                {
                    "use_case",
                    "model",
                    "random_state",
                    "seeds.training",
                    "seeds.model",
                    "training",
                    "tuning",
                    "registration",
                    "forecast",
                },
            ),
            (predict, {"use_case", "prediction"}),
        ):
            dep = next(
                d for d in stage.deps if str(d) == "pipeline/power_cons/params.yaml"
            )
            assert expected <= set(dep.params)
        assert "data/power_cons/metrics/forecast.json" in train.cmd
        assert "mlkit.forecasting.oracle" in oracle.cmd
        assert "--future-covariates" in train.cmd
        assert "--future-covariates" in predict.cmd
        assert params["training"]["end"] == params["prediction"]["end"]
    config = ForecastConfig.model_validate(params)
    assert config.tuning.metric == "mae"
