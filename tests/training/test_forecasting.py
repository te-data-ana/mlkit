"""Focused tests for forecasting validation, evaluation and persistence."""

import logging
import subprocess
import sys
from dataclasses import replace
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest
from mlforecast import MLForecast
from mlforecast.auto import AutoMLForecast
from pydantic import BaseModel
from utilsforecast.feature_engineering import fourier

from mlkit.config.forecasting import ForecastFeatures, FourierSpec
from mlkit.config.tuning import TuningConfig
from mlkit.forecasting import tuning as forecast_tuning
from mlkit.forecasting.config import ForecastEarlyStoppingConfig
from mlkit.forecasting.features import add_fourier_features
from mlkit.forecasting.model import create_forecast_model
from mlkit.forecasting.training import predict_forecast, train_forecast
from mlkit.use_cases import ForecastingUseCase
from mlkit.use_cases.forecasting import ForecastTargetType


class TemperatureFeatures(BaseModel):
    temperature: float


@pytest.mark.unit
def test_forecast_training_import_does_not_load_tabular_workflow() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import mlkit.forecasting.training\n"
                "assert 'mlkit.training' not in sys.modules\n"
                "assert 'mlkit.evaluation' not in sys.modules\n"
            ),
        ],
        check=True,
    )


@pytest.mark.unit
def test_fourier_values_are_stable_across_windows_and_series(
    forecast_case: ForecastingUseCase,
) -> None:
    features = ForecastFeatures(fourier=[FourierSpec(season_length=12, k=2)])
    times = pd.date_range("1969-12-31 23:30", periods=20, freq="10min")
    frame = pd.concat(
        [pd.DataFrame({"zone": zone, "time": times}) for zone in ("a", "b")],
        ignore_index=True,
    )
    reference, _ = fourier(
        pd.DataFrame({"unique_id": "ref", "ds": np.arange(12)}),
        freq=1,
        season_length=12,
        k=2,
    )
    generated = add_fourier_features(
        df=frame, use_case=forecast_case, features=features
    )
    columns = list(features.fourier_feature_columns)
    steps = (
        times.astype("datetime64[ns]").astype("int64") // pd.Timedelta("10min").value
    )
    expected = reference[columns].to_numpy()[steps % 12]
    np.testing.assert_array_equal(
        generated.loc[generated.zone == "a", columns], expected
    )
    np.testing.assert_array_equal(
        generated.loc[generated.zone == "b", columns], expected
    )
    subset = frame.groupby("zone", sort=False).tail(8)
    pd.testing.assert_frame_equal(
        add_fourier_features(df=subset, use_case=forecast_case, features=features),
        generated.loc[subset.index],
    )
    earlier = frame.loc[frame.time < times[12]]
    later = frame.loc[frame.time >= times[12]]
    pd.testing.assert_frame_equal(
        pd.concat(
            [
                add_fourier_features(
                    df=earlier, use_case=forecast_case, features=features
                ),
                add_fourier_features(
                    df=later, use_case=forecast_case, features=features
                ),
            ]
        ).sort_index(),
        generated,
    )
    with pytest.raises(ValueError, match="collide"):
        add_fourier_features(df=generated, use_case=forecast_case, features=features)


@pytest.mark.integration
@pytest.mark.parametrize("with_weather", [False, True])
def test_fourier_training_tuning_and_prediction(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame, with_weather: bool
) -> None:
    case = replace(
        forecast_case, dynamic_features=TemperatureFeatures if with_weather else None
    )
    features = ForecastFeatures(lags=[1], fourier=[FourierSpec(season_length=12, k=2)])
    history = history_df.assign(temperature=15.0) if with_weather else history_df
    result = train_forecast(
        case,
        history,
        model_alias="ridge",
        min_history=2,
        season_length=6,
        features=features,
        num_validation_windows=2,
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
    )
    assert result.feature_config["fourier"] == [{"season_length": 12, "k": 2}]
    future = None
    if with_weather:
        future = (
            pd.MultiIndex.from_product(
                [
                    result.series_ids,
                    pd.date_range(
                        result.cutoff + pd.Timedelta("10min"), periods=6, freq="10min"
                    ),
                ],
                names=["zone", "time"],
            )
            .to_frame(index=False)
            .assign(temperature=15.0)
        )
    kwargs = {
        "model": result.model,
        "use_case": case,
        "features": features,
        "min_history": 2,
        "series_ids": result.series_ids,
        "fitted_cutoff": result.cutoff,
        "future_df": future,
    }
    full = predict_forecast(history_df=history, **kwargs)
    short = predict_forecast(history_df=history.groupby("zone").tail(20), **kwargs)
    pd.testing.assert_frame_equal(full, short)
    assert len(full) == 18
    assert np.isfinite(full["prediction"]).all()
    later_rows = history.groupby("zone", sort=False).tail(6).copy()
    later_rows["time"] += pd.Timedelta("1h")
    later_history = pd.concat([history, later_rows], ignore_index=True)
    if with_weather:
        future = future.copy()
        future["time"] += pd.Timedelta("1h")
    later_kwargs = kwargs | {"future_df": future}
    pd.testing.assert_frame_equal(
        predict_forecast(history_df=later_history, **later_kwargs),
        predict_forecast(
            history_df=later_history.groupby("zone").tail(20), **later_kwargs
        ),
    )
    if with_weather:
        with pytest.raises(ValueError, match="required"):
            predict_forecast(history_df=history, **(kwargs | {"future_df": None}))


@pytest.mark.unit
def test_fourier_and_generated_forecast_names_must_not_collide(
    forecast_case: ForecastingUseCase,
) -> None:
    with pytest.raises(ValueError, match="collide"):
        create_forecast_model(
            use_case=forecast_case,
            model_alias="linreg",
            features=ForecastFeatures(
                date_features=["sin1_12"],
                fourier=[FourierSpec(season_length=12, k=1)],
            ),
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("target_type", "expected_negative"),
    [("continuous", -1.5), ("nonnegative_continuous", 0.0), ("count", 0.0)],
)
def test_target_type_applies_to_rolling_and_batch_predictions(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    target_type: ForecastTargetType,
    expected_negative: float,
) -> None:
    case = replace(forecast_case, target_type=target_type)
    original_cross_validation = MLForecast.cross_validation

    def cross_validation(self: MLForecast, *args: Any, **kwargs: Any) -> pd.DataFrame:
        result = original_cross_validation(self, *args, **kwargs)
        result["forecast"] = np.resize([-1.5, 1.25], len(result))
        return result

    monkeypatch.setattr(MLForecast, "cross_validation", cross_validation)
    result = train_forecast(
        use_case=case,
        df=history_df,
        model_alias="linreg",
        min_history=2,
        season_length=6,
        features=ForecastFeatures.model_validate(
            {"lags": [1], "target_transforms": [{"name": "LocalStandardScaler"}]}
        ),
        num_validation_windows=1,
    )
    assert set(result.predictions["prediction"]) == {expected_negative, 1.25}
    expected_mae = np.abs(
        result.predictions["prediction"] - result.predictions["target"]
    ).mean()
    assert result.metrics["val_prediction_mae"] == pytest.approx(
        expected_mae, abs=0.005
    )

    def predict(self: MLForecast, **kwargs: Any) -> pd.DataFrame:
        del self, kwargs
        index = pd.MultiIndex.from_product(
            [
                result.series_ids,
                pd.date_range(
                    result.cutoff + pd.Timedelta("10min"), periods=6, freq="10min"
                ),
            ],
            names=["zone", "time"],
        )
        frame = index.to_frame(index=False)
        frame["forecast"] = np.resize([-1.5, 1.25], len(frame))
        return frame

    monkeypatch.setattr(MLForecast, "predict", predict)
    forecast = predict_forecast(
        model=result.model,
        use_case=case,
        features=result.features,
        history_df=history_df,
        min_history=2,
        series_ids=result.series_ids,
        fitted_cutoff=result.cutoff,
    )
    assert set(forecast["prediction"]) == {expected_negative, 1.25}

    def nonfinite(self: MLForecast, **kwargs: Any) -> pd.DataFrame:
        return predict(self, **kwargs).assign(forecast=-np.inf)

    monkeypatch.setattr(MLForecast, "predict", nonfinite)
    with pytest.raises(ValueError, match="non-finite"):
        predict_forecast(
            model=result.model,
            use_case=case,
            features=result.features,
            history_df=history_df,
            min_history=2,
            series_ids=result.series_ids,
            fitted_cutoff=result.cutoff,
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("target_type", "expected_loss"),
    [("continuous", 2.0), ("nonnegative_continuous", 1.5), ("count", 1.5)],
)
def test_target_type_applies_to_tuning_loss(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    target_type: ForecastTargetType,
    expected_loss: float,
) -> None:
    original_fit = AutoMLForecast.fit
    captured: list[float] = []

    def fit(self: AutoMLForecast, **kwargs: Any) -> AutoMLForecast:
        captured.append(
            kwargs["loss"](
                pd.DataFrame({"target": [2.0, 3.0], "model": [-1.0, 2.0]}),
                train_df=kwargs["df"],
            )
        )
        with pytest.raises(ValueError, match="invalid predictions"):
            kwargs["loss"](
                pd.DataFrame({"target": [2.0], "model": [-np.inf]}),
                train_df=kwargs["df"],
            )
        return original_fit(self, **kwargs)

    monkeypatch.setattr(AutoMLForecast, "fit", fit)
    train_forecast(
        use_case=replace(forecast_case, target_type=target_type),
        df=history_df,
        model_alias="ridge",
        min_history=2,
        season_length=6,
        features=ForecastFeatures(lags=[1]),
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
    )
    assert captured == [expected_loss]


@pytest.mark.unit
@pytest.mark.parametrize("tuning_enabled", [False, True])
@pytest.mark.parametrize("offset", [10, -20, -1])
@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("target", "contain no nulls"),
        ("temperature", "contain no nulls"),
        ("gap", "timestamp gap|common series timestamp grid"),
    ],
)
def test_training_rejects_missing_history(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    tuning_enabled: bool,
    offset: int,
    problem: str,
    message: str,
) -> None:
    history = history_df.assign(temperature=280.0)
    index = history.index[offset]
    if problem == "gap":
        history = history.drop(index)
    else:
        history.loc[index, problem] = np.nan
    with pytest.raises(ValueError, match=message):
        train_forecast(
            use_case=replace(forecast_case, dynamic_features=TemperatureFeatures),
            df=history,
            model_alias="linreg",
            min_history=2,
            season_length=6,
            features=ForecastFeatures(lags=[1]),
            tuning=TuningConfig(
                enabled=tuning_enabled, n_trials=1, n_splits=2, metric="mae"
            ),
        )


@pytest.mark.integration
def test_tuning_configures_rolling_windows_and_mae(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    features = ForecastFeatures.model_validate(
        {"lags": [1], "target_transforms": [{"name": "LocalStandardScaler"}]}
    )
    original_fit = AutoMLForecast.fit
    captured: dict[str, Any] = {}
    created_model_jobs: list[int] = []
    created_model_seeds: list[int] = []
    original_create_model = forecast_tuning.create_model
    original_sampler = optuna.samplers.TPESampler

    def inspect_create_model(**kwargs: Any) -> Any:
        created_model_jobs.append(kwargs["n_jobs"])
        created_model_seeds.append(kwargs["random_state"])
        return original_create_model(**kwargs)

    def inspect_sampler(**kwargs: Any) -> optuna.samplers.TPESampler:
        captured["sampler_seed"] = kwargs["seed"]
        return original_sampler(**kwargs)

    def inspect_fit(self: AutoMLForecast, **kwargs: Any) -> AutoMLForecast:
        trial = optuna.trial.FixedTrial({})
        first = self.init_config(trial)
        second = self.init_config(trial)
        assert first["target_transforms"][0] is not second["target_transforms"][0]
        assert first["lags"] == [1]
        assert self.fit_config(trial) == {"static_features": []}
        assert self.models["forecast"].model.get_params()["alpha"] == 10
        captured["feature_threads"] = self.num_threads
        captured.update(kwargs)
        assert kwargs["loss"](
            pd.DataFrame({"target": [1.0, 3.0], "model": [1.123, 3.456]}),
            train_df=kwargs["df"],
        ) == pytest.approx((0.123 + 0.456) / 2)
        with pytest.raises(ValueError, match="invalid predictions"):
            kwargs["loss"](
                pd.DataFrame({"target": [1.0], "model": [np.nan]}),
                train_df=kwargs["df"],
            )
        return original_fit(self, **kwargs)

    monkeypatch.setattr(AutoMLForecast, "fit", inspect_fit)
    monkeypatch.setattr(forecast_tuning, "create_model", inspect_create_model)
    monkeypatch.setattr(optuna.samplers, "TPESampler", inspect_sampler)
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="ridge",
        model_params={"alpha": 10},
        min_history=12,
        season_length=6,
        features=features,
        step_size=2,
        refit_every=None,
        random_state=7,
        training_random_state=13,
        model_random_state=31,
        n_jobs=2,
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
    )
    assert captured["df"]["time"].max() == result.predictions["origin"].min()
    assert captured["n_windows"] == 2
    assert captured["h"] == 6
    assert captured["num_samples"] == 1
    assert captured["optimize_kwargs"] == {"n_jobs": 2}
    assert captured["feature_threads"] == 1
    assert created_model_jobs == [1]
    assert created_model_seeds == [31]
    assert captured["sampler_seed"] == 13
    assert result.model.models_["forecast"].get_params()["random_state"] == 31
    assert result.tuning is not None
    assert (result.tuning.random_state, result.tuning.model_random_state) == (13, 31)
    assert captured["step_size"] == 2
    assert captured["refit"] is False
    assert (captured["id_col"], captured["time_col"], captured["target_col"]) == (
        "zone",
        "time",
        "target",
    )
    assert "Starting forecast tuning" in caplog.text
    assert "Forecast tuning completed" in caplog.text
    assert "Forecast hyperparameter tuning is disabled" not in caplog.text


@pytest.mark.integration
def test_lightgbm_forecast_stops_without_tuning(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setups: list[dict[str, Any]] = []
    original_setup = forecast_tuning._setup_lightgbm_cv

    def setup(cv: Any, **kwargs: Any) -> None:
        setups.append(kwargs)
        original_setup(cv, **kwargs)

    monkeypatch.setattr(forecast_tuning, "_setup_lightgbm_cv", setup)
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="lgbm",
        model_params={"n_estimators": 7, "verbosity": -1},
        early_stopping=ForecastEarlyStoppingConfig(
            n_windows=2, eval_every=3, early_stopping_evals=10
        ),
        min_history=2,
        season_length=6,
        features=ForecastFeatures(lags=[1]),
        num_validation_windows=2,
        step_size=2,
        refit_every=None,
    )

    assert result.tuning is None
    assert result.early_stopping is not None
    assert result.early_stopping["n_windows"] == 2
    assert result.early_stopping["n_estimators_cap"] == 7
    assert 1 <= result.early_stopping["best_iteration"] <= 7
    assert (
        result.model.models_["forecast"].n_estimators
        == (result.early_stopping["best_iteration"])
    )
    assert setups[0]["n_windows"] == 2
    assert setups[0]["df"]["time"].max() == result.predictions["origin"].min()


@pytest.mark.integration
def test_disabled_forecast_stopping_without_tuning_uses_estimator_cap(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_selection(**kwargs: Any) -> None:
        raise AssertionError(f"Unexpected stopping selection: {kwargs}")

    monkeypatch.setattr(
        forecast_tuning, "select_forecast_iterations", unexpected_selection
    )
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="lgbm",
        model_params={"n_estimators": 2, "verbosity": -1},
        early_stopping=ForecastEarlyStoppingConfig(enabled=False),
        min_history=2,
        season_length=6,
        features=ForecastFeatures(lags=[1]),
        num_validation_windows=1,
        refit_every=None,
    )

    assert result.early_stopping is None
    assert result.model.models_["forecast"].n_estimators == 2


@pytest.mark.unit
def test_forecast_stopping_requires_pre_evaluation_history(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    times = history_df["time"].drop_duplicates().sort_values()
    short_history = history_df.loc[history_df["time"].isin(times.iloc[:20])]

    with pytest.raises(ValueError, match="early-stopping windows"):
        train_forecast(
            use_case=forecast_case,
            df=short_history,
            model_alias="lgbm",
            model_params={"n_estimators": 2, "verbosity": -1},
            min_history=2,
            season_length=6,
            features=ForecastFeatures(lags=[1]),
            num_validation_windows=1,
            step_size=6,
        )


@pytest.mark.integration
def test_lightgbm_forecast_tuning_selects_iterations_and_respects_boundaries(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setups: list[dict[str, Any]] = []
    original_setup = forecast_tuning._setup_lightgbm_cv

    def setup(cv: Any, **kwargs: Any) -> None:
        assert cv.num_threads == cv.bst_threads == cv.ts.num_threads == 1
        setups.append(kwargs)
        original_setup(cv, **kwargs)
        assert len(cv.items) == 2
        assert all(
            booster.train_set.params["min_child_samples"]
            == kwargs["params"]["min_child_samples"]
            for _, booster, _ in cv.items
        )

    monkeypatch.setattr(forecast_tuning, "_setup_lightgbm_cv", setup)
    case = replace(forecast_case, dynamic_features=TemperatureFeatures)
    result = train_forecast(
        case,
        history_df.assign(temperature=15.0),
        model_alias="lgbm",
        model_params={"n_estimators": 7, "verbosity": -1},
        early_stopping=ForecastEarlyStoppingConfig(
            eval_every=3, early_stopping_evals=10
        ),
        features=ForecastFeatures.model_validate(
            {
                "lags": [1],
                "fourier": [{"season_length": 12, "k": 1}],
                "target_transforms": [{"name": "LocalStandardScaler"}],
            }
        ),
        min_history=2,
        season_length=6,
        num_validation_windows=2,
        step_size=2,
        refit_every=None,
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
        model_random_state=31,
    )
    assert result.tuning is not None
    assert result.tuning.early_stopping is not None
    best = result.tuning.best_params["n_estimators"]
    assert best in (3, 6, 7)
    assert result.model.models_["forecast"].n_estimators == best
    assert result.tuning.early_stopping["n_estimators_cap"] == 7
    assert setups[0]["df"]["time"].max() == result.predictions["origin"].min()
    assert setups[0]["params"]["random_state"] == 31
    assert setups[0]["step_size"] == 2
    assert result.refit_every is None
    comparison, _ = create_forecast_model(
        case,
        "lgbm",
        features=result.features,
        model_params={"verbosity": -1} | result.tuning.best_params,
        random_state=31,
        n_jobs=1,
    )
    scored = comparison.cross_validation(
        df=setups[0]["df"],
        n_windows=2,
        h=case.horizon,
        id_col=case.series_column,
        time_col=case.time_column,
        target_col=case.target_column,
        step_size=2,
        static_features=[],
        refit=1,
    )
    assert result.tuning.best_score == pytest.approx(
        np.mean(np.abs(scored["target"] - scored["forecast"]))
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("scores", "cap", "expected_rounds", "best", "expected_score"),
    [
        ([3.0, 2.0, 1.0], 7, [3, 3, 1], 7, 1.0),
        ([1.5, 1.0, 1.6], 10, [3, 3, 3], 6, 1.0),
        ([0.0], 10, [3], 3, 0.0),
    ],
)
def test_lightgbm_tuning_stopping_and_cap(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    scores: list[float],
    cap: int,
    expected_rounds: list[int],
    best: int,
    expected_score: float,
) -> None:
    increments: list[int] = []

    class FakeCV:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.ts = type("FakeTimeSeries", (), {})()

        def partial_fit(self, count: int) -> float:
            increments.append(count)
            return scores[len(increments) - 1]

    def setup(cv: Any, **kwargs: Any) -> None:
        del cv
        metric = kwargs["metric"]
        assert metric([2.0, 3.0], [-1.0, 2.0], None, None) == 1.5
        with pytest.raises(ValueError, match="invalid predictions"):
            metric([1.0], [np.nan], None, None)

    monkeypatch.setattr(forecast_tuning, "LightGBMCV", FakeCV)
    monkeypatch.setattr(forecast_tuning, "_setup_lightgbm_cv", setup)
    result = forecast_tuning.tune_forecast(
        replace(forecast_case, target_type="count"),
        history_df,
        model_alias="lgbm",
        model_params={"n_estimators": cap},
        features=ForecastFeatures(lags=[1]),
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
        early_stopping=ForecastEarlyStoppingConfig(
            eval_every=3, early_stopping_evals=2
        ),
        random_state=42,
        n_jobs=1,
        step_size=2,
        refit_every=None,
    )
    assert increments == expected_rounds
    assert result.best_params["n_estimators"] == best
    assert result.best_score == expected_score


@pytest.mark.integration
def test_disabled_forecast_lightgbm_stopping_uses_automl(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_cv(**kwargs: Any) -> None:
        raise AssertionError(f"Unexpected LightGBMCV: {kwargs}")

    monkeypatch.setattr(forecast_tuning, "LightGBMCV", unexpected_cv)
    result = train_forecast(
        forecast_case,
        history_df,
        model_alias="lgbm",
        model_params={"n_estimators": 2, "verbosity": -1},
        early_stopping=ForecastEarlyStoppingConfig(enabled=False),
        min_history=2,
        season_length=6,
        features=ForecastFeatures(lags=[1]),
        tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
    )
    assert result.tuning is not None
    assert result.tuning.early_stopping is None
    assert result.model.models_["forecast"].n_estimators == 2


@pytest.mark.integration
def test_lightgbm_cv_uses_tuned_dataset_parameters(
    forecast_case: ForecastingUseCase,
) -> None:
    from mlforecast.lgb_cv import LightGBMCV

    case = replace(forecast_case, horizon=4)
    history = pd.DataFrame(
        {
            "zone": "a",
            "time": pd.date_range("2020-01-01", periods=100, freq="10min"),
            "target": np.resize(np.r_[np.ones(7), np.zeros(43)], 100),
        }
    )
    cv = LightGBMCV(freq=case.frequency, lags=[1])
    cv.bst_threads = 1
    cv.ts.num_threads = 1
    forecast_tuning._setup_lightgbm_cv(
        cv,
        df=history,
        use_case=case,
        n_windows=2,
        step_size=4,
        params={"min_child_samples": 5, "verbosity": -1},
        metric=lambda y, p, _ids, _dates: float(np.mean(np.abs(y - p))),
    )
    cv.partial_fit(1)
    assert all(booster.feature_importance()[0] > 0 for _, booster, _ in cv.items)


@pytest.mark.unit
@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 0},
        {"num_iterations": 5},
        {"num_threads": 2},
        {"seed": 3},
        {"boosting_type": "dart"},
        {"objective": lambda *_args: None},
    ],
)
def test_forecast_lightgbm_rejects_conflicting_stopping_parameters(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    params: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="LightGBM"):
        forecast_tuning.tune_forecast(
            forecast_case,
            history_df,
            model_alias="lgbm",
            model_params=params,
            features=ForecastFeatures(lags=[1]),
            tuning=TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
            random_state=42,
            n_jobs=1,
            step_size=2,
            refit_every=None,
        )


@pytest.mark.integration
def test_parallel_lightgbm_forecast_trials_respect_cpu_budget(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_setup = forecast_tuning._setup_lightgbm_cv
    trial_threads: list[tuple[int, int]] = []

    def setup(cv: Any, **kwargs: Any) -> None:
        original_setup(cv, **kwargs)
        trial_threads.append((cv.ts.num_threads, cv.items[0][1].params["num_threads"]))

    monkeypatch.setattr(forecast_tuning, "_setup_lightgbm_cv", setup)
    result = forecast_tuning.tune_forecast(
        forecast_case,
        history_df,
        model_alias="lgbm",
        model_params={"n_estimators": 2, "verbosity": -1},
        features=ForecastFeatures(lags=[1]),
        tuning=TuningConfig(enabled=True, n_trials=2, n_splits=2, metric="mae"),
        early_stopping=ForecastEarlyStoppingConfig(eval_every=1),
        random_state=42,
        n_jobs=2,
        step_size=2,
        refit_every=1,
    )
    assert trial_threads == [(1, 1), (1, 1)]
    assert 1 <= result.best_params["n_estimators"] <= 2


@pytest.mark.integration
def test_lightgbm_tuning_is_independent_of_outer_targets(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    kwargs = {
        "model_alias": "lgbm",
        "model_params": {"n_estimators": 4, "verbosity": -1},
        "features": ForecastFeatures(lags=[1]),
        "early_stopping": ForecastEarlyStoppingConfig(eval_every=2),
        "min_history": 2,
        "season_length": 6,
        "num_validation_windows": 2,
        "step_size": 2,
        "tuning": TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
    }
    original = train_forecast(forecast_case, history_df, **kwargs)
    origin = original.predictions["origin"].min()
    changed = history_df.copy()
    changed.loc[changed["time"] > origin, "target"] += 5000
    other = train_forecast(forecast_case, changed, **kwargs)
    assert other.tuning == original.tuning
    np.testing.assert_allclose(
        original.predictions.query("origin == @origin")["prediction"],
        other.predictions.query("origin == @origin")["prediction"],
    )


@pytest.mark.unit
@pytest.mark.parametrize("n_jobs", [0, -2, True])
def test_train_forecast_rejects_invalid_job_budgets(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    n_jobs: int,
) -> None:
    with pytest.raises(ValueError, match="n_jobs"):
        train_forecast(
            use_case=forecast_case,
            df=history_df,
            model_alias="linreg",
            min_history=12,
            season_length=6,
            features=forecast_features,
            n_jobs=n_jobs,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "options",
    [
        {"random_state": True},
        {"training_random_state": -1},
        {"model_random_state": 2**32},
        {"model_params": {"random_state": 7}},
    ],
)
def test_train_forecast_rejects_invalid_seeds(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    options: dict,
) -> None:
    with pytest.raises(ValueError):
        train_forecast(
            use_case=forecast_case,
            df=history_df,
            model_alias="ridge",
            min_history=12,
            season_length=6,
            features=forecast_features,
            **options,
        )


@pytest.mark.integration
def test_train_forecast_normalizes_all_cpu_budget_for_features(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mlkit.forecasting.training.effective_n_jobs", lambda _: 3)
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
        n_jobs=-1,
    )

    assert result.model.ts.num_threads == 3
    assert result.model.models["forecast"].n_jobs == -1


@pytest.mark.integration
def test_disabled_tuning_preserves_forecasting_behavior(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    def unexpected_tuning(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Tuning should not run when disabled.")

    monkeypatch.setattr("mlkit.forecasting.training.tune_forecast", unexpected_tuning)
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
        tuning=TuningConfig(metric="mae"),
    )
    assert result.tuning is None
    assert len(result.predictions) == 3 * 18
    messages = [
        "Validated forecast history:",
        "Forecast hyperparameter tuning is disabled.",
        "Starting rolling forecast cross-validation.",
        "Rolling forecast cross-validation completed",
        "Aggregate forecast and seasonal-naive baseline metrics:",
        "Starting final forecast fit on all history.",
        "Final forecast fit completed",
    ]
    positions = [caplog.text.index(message) for message in messages]
    assert positions == sorted(positions)
    assert str(result.metrics) in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize("step_size", [2, 8])
def test_tuning_excludes_outer_windows_and_freezes_parameters(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    step_size: int,
) -> None:
    features = ForecastFeatures.model_validate(
        {
            "lags": [1, 6],
            "date_features": ["hour"],
            "target_transforms": [{"name": "LocalStandardScaler"}],
        }
    )
    kwargs = {
        "model_alias": "ridge",
        "model_params": {"alpha": 10000.0},
        "min_history": 12,
        "season_length": 6,
        "features": features,
        "num_validation_windows": 3,
        "step_size": step_size,
        "random_state": 7,
        "tuning": TuningConfig(enabled=True, n_trials=2, n_splits=2, metric="mae"),
    }
    result = train_forecast(use_case=forecast_case, df=history_df, **kwargs)
    first_origin = result.predictions["origin"].min()
    assert result.tuning is not None
    assert pd.Timestamp(result.tuning.cutoff) == first_origin
    assert result.tuning.metric == "mae"
    assert np.isfinite(result.tuning.best_score)
    assert result.model_config["alpha"] == result.tuning.best_params["alpha"]
    assert result.model_config["alpha"] != 10000.0
    assert (
        result.model.models_["forecast"].get_params()["alpha"]
        == result.model_config["alpha"]
    )
    assert result.cutoff == history_df["time"].max()
    assert (
        result.feature_config["target_transforms"][0]["name"] == "LocalStandardScaler"
    )

    changed = history_df.copy()
    changed.loc[changed["time"] > first_origin, "target"] += 5000
    other = train_forecast(use_case=forecast_case, df=changed, **kwargs)
    assert other.tuning == result.tuning
    left = result.predictions.query("origin == @first_origin")
    right = other.predictions.query("origin == @first_origin")
    np.testing.assert_allclose(left["prediction"], right["prediction"])
    np.testing.assert_allclose(left["baseline"], right["baseline"])


@pytest.mark.integration
def test_tuning_rejects_missing_space_and_insufficient_history(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    kwargs = {
        "min_history": 12,
        "season_length": 6,
        "features": forecast_features,
        "tuning": TuningConfig(enabled=True, n_trials=1, n_splits=2, metric="mae"),
    }
    with pytest.raises(ValueError, match="does not define an Optuna search space"):
        train_forecast(
            use_case=forecast_case,
            df=history_df,
            model_alias="linreg",
            **kwargs,
        )
    short = history_df.groupby("zone").head(35)
    with pytest.raises(ValueError, match="Insufficient history for forecast tuning"):
        train_forecast(use_case=forecast_case, df=short, model_alias="ridge", **kwargs)


@pytest.mark.integration
@pytest.mark.parametrize("season_length", [4, 8])
def test_daily_frequency_forecasting(
    history_df: pd.DataFrame, season_length: int
) -> None:
    case = ForecastingUseCase(
        name="daily",
        description=None,
        series_column="zone",
        time_column="time",
        target_column="target",
        horizon=6,
        frequency="D",
    )
    history_df["time"] = pd.to_datetime(history_df["time"].dt.date) + pd.to_timedelta(
        history_df.groupby("zone").cumcount(), unit="D"
    )
    result = train_forecast(
        use_case=case,
        df=history_df,
        model_alias="linreg",
        min_history=7,
        season_length=season_length,
        features=ForecastFeatures(lags=[1, 7], date_features=["dayofweek"]),
    )
    errors = []
    for (origin, series), window in result.predictions.groupby(["origin", "zone"]):
        group = history_df.loc[
            (history_df["time"] <= origin) & (history_df["zone"] == series)
        ]
        targets = group.sort_values("time")["target"].to_numpy(dtype=float)
        scale = np.mean(np.abs(targets[season_length:] - targets[:-season_length]))
        errors.extend(np.abs(window["prediction"] - window["target"]) / scale)
        np.testing.assert_array_equal(
            window.sort_values("time")["baseline"],
            np.resize(targets[-season_length:], 6),
        )
    assert result.metrics["val_prediction_mase"] == pytest.approx(
        np.mean(errors), abs=5e-6
    )
    assert result.metrics["val_prediction_mean_error"] == pytest.approx(
        (result.predictions["prediction"] - result.predictions["target"]).mean(),
        abs=5e-6,
    )
    assert "val_baseline_mase" in result.metrics
    assert "prediction_mase" in result.window_metrics[0]
    assert "_mase_scale" not in result.predictions
    assert "split" not in result.predictions
    assert result.predictions["time"].max() == result.cutoff


@pytest.mark.integration
def test_rolling_predictions_do_not_use_future_targets(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    kwargs = {
        "model_alias": "linreg",
        "num_validation_windows": 3,
        "min_history": 12,
        "season_length": 6,
        "features": forecast_features,
    }
    original = train_forecast(forecast_case, history_df, **kwargs)
    first_origin = original.predictions["origin"].min()
    modified = history_df.copy()
    modified.loc[modified["time"] > first_origin, "target"] += 5000
    changed = train_forecast(forecast_case, modified, **kwargs)
    left = original.predictions.query("origin == @first_origin")
    right = changed.predictions.query("origin == @first_origin")
    np.testing.assert_allclose(left["prediction"], right["prediction"])
    np.testing.assert_allclose(left["baseline"], right["baseline"])
    assert len(original.predictions) == 3 * 18
    assert original.cutoff == history_df["time"].max()
    test_history_df = history_df.loc[history_df["time"] <= original.cutoff]
    forecast = predict_forecast(
        model=original.model,
        use_case=forecast_case,
        features=original.features,
        history_df=test_history_df,
        min_history=12,
        series_ids=original.series_ids,
        fitted_cutoff=original.cutoff,
    )
    assert len(forecast) == 18
    assert forecast["time"].min() == original.cutoff + pd.Timedelta("10min")
    assert forecast["time"].max() == original.cutoff + pd.Timedelta("60min")
    with pytest.raises(ValueError, match="fitted series"):
        predict_forecast(
            model=original.model,
            use_case=forecast_case,
            features=original.features,
            history_df=test_history_df.query("zone != 'c'"),
            min_history=12,
            series_ids=original.series_ids,
            fitted_cutoff=original.cutoff,
        )


@pytest.mark.integration
def test_training_with_date_features_and_no_lags(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=1,
        season_length=6,
        features=ForecastFeatures(date_features=["hour"]),
    )
    assert len(result.predictions) == 3 * 18


@pytest.mark.integration
def test_constant_series_has_undefined_mase(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    history_df["target"] = 1.0
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
    )

    assert result.metrics["val_prediction_mase"] is None
    assert result.metrics["val_baseline_mase"] is None
    assert "'val_prediction_mase': None" in caplog.text
    assert "'val_baseline_mase': None" in caplog.text
    assert all(window["prediction_mase"] is None for window in result.window_metrics)
    assert all(window["baseline_mase"] is None for window in result.window_metrics)


@pytest.mark.integration
def test_training_with_lag_transforms_and_no_raw_lags(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    features = ForecastFeatures.model_validate(
        {
            "lag_transforms": {
                "RollingMean": [{"lags": [1], "params": {"window_size": 4}}]
            }
        }
    )
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=4,
        season_length=6,
        features=features,
    )
    assert len(result.predictions) == 3 * 18


@pytest.mark.integration
def test_differenced_target_accepts_declared_minimum_history(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    min_history = 14
    features = ForecastFeatures.model_validate(
        {
            "lags": [1, 6, 12],
            "date_features": ["hour"],
            "target_transforms": [
                {"name": "Differences", "params": {"differences": [2]}}
            ],
        }
    )
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=min_history,
        season_length=6,
        features=features,
    )
    history = history_df.loc[history_df["time"] <= result.cutoff]
    minimum = history.groupby("zone").tail(min_history)
    forecast = predict_forecast(
        model=result.model,
        use_case=forecast_case,
        features=result.features,
        history_df=minimum,
        min_history=min_history,
        series_ids=result.series_ids,
        fitted_cutoff=result.cutoff,
    )
    assert len(forecast) == 18
    assert np.isfinite(forecast["prediction"]).all()


@pytest.mark.integration
@pytest.mark.parametrize("step_size", [2, 8])
@pytest.mark.parametrize(("refit_every", "expected_fits"), [(None, 2), (2, 3)])
def test_validation_spacing_and_refit_cadence(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    monkeypatch: pytest.MonkeyPatch,
    refit_every: int | None,
    expected_fits: int,
    step_size: int,
) -> None:
    fits = []
    original_fit = MLForecast.fit

    def track_fit(self, *args, **kwargs):
        df = kwargs.get("df", args[0] if args else None)
        fits.append(df["time"].max())
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(MLForecast, "fit", track_fit)
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
        num_validation_windows=3,
        step_size=step_size,
        refit_every=refit_every,
    )
    origins = sorted(result.predictions["origin"].unique())
    assert origins == [
        result.cutoff - pd.Timedelta(minutes=10 * (6 + step_size * offset))
        for offset in (2, 1, 0)
    ]
    assert len(result.predictions) == 3 * 3 * 6
    assert len(fits) == expected_fits
    assert fits[-1] == result.cutoff


@pytest.mark.integration
def test_cv_matches_explicit_first_origin_with_target_transforms(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    features = ForecastFeatures.model_validate(
        {
            "lags": [1, 6],
            "target_transforms": [
                {"name": "Differences", "params": {"differences": [2]}},
                {"name": "LocalStandardScaler"},
            ],
        }
    )
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=8,
        season_length=6,
        features=features,
    )
    origin = result.predictions["origin"].min()
    history = history_df.loc[history_df["time"] <= origin]
    model, _ = create_forecast_model(forecast_case, "linreg", features=features)
    model.fit(
        history, id_col="zone", time_col="time", target_col="target", static_features=[]
    )
    expected = predict_forecast(
        model=model,
        use_case=forecast_case,
        features=features,
        history_df=history,
        min_history=8,
        series_ids=result.series_ids,
        fitted_cutoff=origin,
    )
    actual = (
        result.predictions.loc[
            result.predictions["origin"] == origin, ["zone", "time", "prediction"]
        ]
        .sort_values(["zone", "time"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-10)


@pytest.mark.integration
def test_forecast_rejects_earlier_or_off_grid_history(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
    )
    for history in (
        history_df.loc[history_df["time"] < result.cutoff],
        history_df.assign(time=history_df["time"] + pd.Timedelta(minutes=1)),
    ):
        with pytest.raises(ValueError, match="fitted cutoff grid"):
            predict_forecast(
                model=result.model,
                use_case=forecast_case,
                features=result.features,
                history_df=history,
                min_history=12,
                series_ids=result.series_ids,
                fitted_cutoff=result.cutoff,
            )


@pytest.mark.integration
def test_insufficient_history_and_unavailable_mase_scale(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    history = history_df.groupby("zone").head(12)
    kwargs = {
        "model_alias": "linreg",
        "min_history": 1,
        "season_length": 6,
        "features": ForecastFeatures(lags=[1]),
        "num_validation_windows": 1,
    }
    result = train_forecast(use_case=forecast_case, df=history, **kwargs)
    assert result.metrics["val_prediction_mase"] is None
    with pytest.raises(ValueError, match="Insufficient history"):
        train_forecast(
            use_case=forecast_case,
            df=history.groupby("zone").head(11),
            **kwargs,
        )
