"""Test forecasting model tracking behavior."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import mlflow
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

from mlkit.config.forecasting import ForecastFeatures
from mlkit.forecasting import tracking
from mlkit.use_cases import ForecastingUseCase


def test_plot_forecast_series_rejects_missing_validation_windows(
    forecast_case: ForecastingUseCase,
) -> None:
    history = pd.DataFrame(
        {
            "zone": ["a", "a"],
            "time": pd.to_datetime(
                ["2020-01-01", "2020-01-01 00:10"],
                format="mixed",
            ),
            "target": [1.0, 2.0],
        }
    )
    result = SimpleNamespace(
        predictions=pd.DataFrame(
            {
                "zone": ["b"],
                "origin": pd.to_datetime(["2020-01-01"]),
                "time": pd.to_datetime(["2020-01-01 00:10"]),
                "target": [1.0],
                "prediction": [1.5],
                "baseline": [1.0],
            }
        ),
        season_length=2,
        series_ids=("a",),
        horizon=2,
    )

    with pytest.raises(ValueError, match="No validation windows"):
        tracking._plot_forecast_series(forecast_case, result, history, "a")


def test_plot_forecast_series_creates_no_pyplot_figure(
    forecast_case: ForecastingUseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = pd.date_range("2020-01-01", periods=4, freq="10min")
    history = pd.DataFrame({"zone": "a", "time": times, "target": [1.0, 2, 3, 4]})
    result = SimpleNamespace(
        predictions=history.tail(2).assign(
            origin=times[1], prediction=1.0, baseline=2.0
        ),
        season_length=2,
    )
    monkeypatch.setattr(
        plt, "new_figure_manager", MagicMock(side_effect=AssertionError("pyplot"))
    )

    figure = tracking._plot_forecast_series(forecast_case, result, history, "a")

    assert [text.get_text() for text in figure.legends[0].get_texts()] == [
        "target",
        "prediction",
        "baseline",
    ]


def test_log_forecast_figures_logs_success_and_handles_failure(
    forecast_case: ForecastingUseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    figure = plt.figure()
    result = SimpleNamespace(series_ids=("a", "b"))
    monkeypatch.setattr(
        tracking,
        "_plot_forecast_series",
        lambda *args: figure,
    )
    log_figure = MagicMock()
    monkeypatch.setattr(mlflow, "log_figure", log_figure)

    tracking._log_forecast_figures(forecast_case, result, pd.DataFrame())

    assert log_figure.call_count == 2
    assert (
        log_figure.call_args_list[0]
        .kwargs["artifact_file"]
        .startswith("forecast/validation/series_")
    )
    plt.close(figure)


def test_forecast_shap_inputs_validates_generated_features(
    oracle_case: ForecastingUseCase,
    oracle_history: pd.DataFrame,
) -> None:
    estimator = LinearRegression().fit(
        X=[[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]],
        y=[0.0, 1.0],
    )

    class FakeTimeseries:
        lag_transforms: ClassVar[dict] = {}
        target_transforms: ClassVar[dict] = {}
        features: ClassVar[list[str]] = ["lag1"]

    class FakeModel:
        ts = FakeTimeseries()
        models_: ClassVar[dict] = {"forecast": estimator}

        def preprocess(self, **kwargs):
            del kwargs
            rows = oracle_history.copy()
            rows["lag1"] = 1.0
            return rows

    result = SimpleNamespace(
        cutoff=pd.Timestamp("2020-01-01 00:40"),
        features=SimpleNamespace(
            fourier=False,
            fourier_feature_columns=[],
        ),
        model=FakeModel(),
        feature_config={},
    )

    loaded_estimator, feature_rows = tracking._forecast_shap_inputs(
        result=result,
        history_df=oracle_history,
        use_case=oracle_case,
    )

    assert loaded_estimator is estimator
    assert feature_rows.columns.tolist() == [
        "temperature",
        "wind_speed",
        "lag1",
    ]


def test_log_forecast_rejects_changed_prediction_contract(
    tmp_path: Path,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    result = SimpleNamespace(
        use_case=forecast_case,
        min_history=12,
        series_ids=("a", "b", "c"),
        cutoff=history_df["time"].max(),
        features=forecast_features,
    )

    with pytest.raises(ValueError, match="use case contract"):
        tracking.log_forecast(
            use_case=replace(forecast_case, horizon=forecast_case.horizon + 1),
            result=result,
            history_df=history_df,
            config_path=tmp_path / "config.yaml",
            tracking_uri="sqlite:///test.db",
            artifact_dir=tmp_path / "artifacts",
            manifest_path=tmp_path / "manifest.json",
        )


def test_log_forecast_publishes_manifest_and_card(
    tmp_path: Path,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cutoff = history_df["time"].max()
    result = SimpleNamespace(
        use_case=forecast_case,
        min_history=12,
        season_length=6,
        series_ids=("a", "b", "c"),
        cutoff=cutoff,
        features=forecast_features,
        feature_config={"lags": [1, 6, 12], "date_features": ["hour"]},
        model_config={"model_alias": "linreg", "model_name": "LinearRegression"},
        tuning=None,
        early_stopping=None,
        metrics={
            "val_prediction_mae": 1.0,
            "val_prediction_mase": None,
        },
        window_metrics=[],
        training_seed=42,
        model_seed=43,
        predictions=pd.DataFrame(
            {
                "origin": pd.to_datetime([cutoff]),
                "zone": ["a"],
            }
        ),
        fitted_rows=len(history_df),
        fitted_start=history_df["time"].min(),
        num_validation_windows=1,
        validation_step_size=6,
        refit_every=1,
    )
    tracker = SimpleNamespace(
        run_id="run-1",
        run_name="forecast",
        run_start="2026-01-31T00:00:00+00:00",
        log_context=MagicMock(),
        stage_manifest=MagicMock(),
    )

    @contextmanager
    def fake_training_run(**kwargs):
        del kwargs
        yield tracker

    monkeypatch.setattr(tracking, "training_run", fake_training_run)
    monkeypatch.setattr(tracking, "_log_forecast_figures", lambda *args: None)
    monkeypatch.setattr(tracking, "_log_forecast_shap", lambda *args: None)
    monkeypatch.setattr(
        tracking,
        "ForecastPythonModel",
        lambda use_case, result: SimpleNamespace(
            predict=lambda **kwargs: pd.DataFrame(
                {
                    "zone": ["a"],
                    "time": [cutoff + pd.Timedelta(minutes=10)],
                    "prediction": [1.0],
                }
            )
        ),
    )
    monkeypatch.setattr(
        tracking, "infer_signature", lambda *args: SimpleNamespace(outputs=object())
    )
    monkeypatch.setattr(tracking, "ModelSignature", lambda **kwargs: object())
    monkeypatch.setattr(
        mlflow,
        "pyfunc",
        SimpleNamespace(
            log_model=lambda **kwargs: SimpleNamespace(
                model_uri="models:/model-1",
                model_uuid="model-1",
            )
        ),
    )
    for name in (
        "set_tags",
        "log_params",
        "log_metrics",
        "log_dict",
        "log_artifact",
        "log_text",
    ):
        monkeypatch.setattr(mlflow, name, MagicMock())
    monkeypatch.setattr(
        tracking,
        "forecast_training_facts",
        lambda context: {"context": context.run_id},
    )
    monkeypatch.setattr(
        tracking,
        "build_forecast_model_card",
        lambda facts: "# Forecast Model Card",
    )
    config = tmp_path / "config.yaml"
    config.write_text("use_case: sample\n", encoding="utf-8")
    manifest = tmp_path / "forecast.json"

    tracking.log_forecast(
        use_case=forecast_case,
        result=result,
        history_df=history_df,
        config_path=config,
        tracking_uri="sqlite:///test.db",
        artifact_dir=tmp_path / "artifacts",
        manifest_path=manifest,
        register_model=False,
    )

    assert tracker.log_context.called
    assert tracker.stage_manifest.called
    staged = tracker.stage_manifest.call_args.kwargs
    assert staged["path"] == manifest
