"""Tests for forecast MLflow persistence."""

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Annotated
from unittest.mock import DEFAULT, patch

import mlflow
import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel, Field, ValidationError

from mlkit.config.forecasting import ForecastFeatures, FourierSpec
from mlkit.forecasting.model_card import (
    ForecastModelCardContext,
    build_forecast_model_card,
    forecast_training_facts,
)
from mlkit.forecasting.model_loader import load_forecast_model
from mlkit.forecasting.tracking import (
    _forecast_shap_inputs,
    _log_forecast_figures,
    _log_forecast_shap,
    _plot_forecast_series,
    log_forecast,
)
from mlkit.forecasting.training import predict_forecast, train_forecast
from mlkit.forecasting.tuning import ForecastTuningResult
from mlkit.tracking.manifest import ForecastingManifest
from mlkit.use_cases import ForecastingUseCase


class WeatherFeatures(BaseModel):
    weather: Annotated[float, Field(ge=0, le=100)]


@pytest.mark.integration
def test_count_forecast_with_dynamic_features_round_trips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    case = replace(
        forecast_case,
        target_type="count",
        dynamic_features=WeatherFeatures,
    )
    features = ForecastFeatures(lags=[1], fourier=[FourierSpec(season_length=12, k=2)])
    history = history_df.assign(weather=10.0)
    result = train_forecast(
        use_case=case,
        df=history,
        model_alias="linreg",
        min_history=2,
        season_length=6,
        features=features,
        num_validation_windows=1,
    )
    index = pd.MultiIndex.from_product(
        [
            result.series_ids,
            pd.date_range(
                result.cutoff + pd.Timedelta("10min"), periods=6, freq="10min"
            ),
        ],
        names=["zone", "time"],
    )
    future = index.to_frame(index=False).assign(weather=11.0)
    monkeypatch.setattr(
        "mlkit.forecasting.tracking._log_forecast_shap", lambda *_args: None
    )
    monkeypatch.setattr(
        "mlkit.forecasting.tracking._log_forecast_figures", lambda *_args: None
    )
    config = tmp_path / "config.yaml"
    config.write_text("model_alias: linreg\n", encoding="utf-8")
    path = tmp_path / "manifest.json"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    log_forecast(
        use_case=case,
        result=result,
        history_df=history,
        config_path=config,
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        manifest_path=path,
        future_example=future,
    )
    mlflow.set_tracking_uri(tracking_uri)
    manifest = ForecastingManifest.read(path)
    assert manifest.training.target_type == "count"
    assert manifest.training.dynamic_features == ("weather",)
    assert manifest.training.fourier == tuple(features.fourier)
    _, shap_inputs = _forecast_shap_inputs(
        result=result, history_df=history, use_case=case
    )
    assert list(shap_inputs.columns) == [
        "weather",
        *features.fourier_feature_columns,
        "lag1",
    ]
    loaded = load_forecast_model(use_case=case, manifest=manifest)
    expected = predict_forecast(
        model=result.model,
        use_case=case,
        features=result.features,
        history_df=history,
        min_history=2,
        series_ids=result.series_ids,
        fitted_cutoff=result.cutoff,
        future_df=future,
    )
    actual = loaded.predict(pd.concat([history, future], ignore_index=True))
    pd.testing.assert_frame_equal(actual, expected)
    assert actual["prediction"].ge(0).all()
    with pytest.raises(ValidationError, match="less than or equal to 100"):
        loaded.predict(
            pd.concat([history, future.assign(weather=101)], ignore_index=True)
        )
    with pytest.raises(ValueError, match="use case contract"):
        load_forecast_model(
            use_case=replace(case, horizon=case.horizon + 1), manifest=manifest
        )


@pytest.mark.integration
def test_fourier_only_model_round_trips_without_future_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    case = forecast_case
    features = ForecastFeatures(lags=[1], fourier=[FourierSpec(season_length=12, k=2)])
    result = train_forecast(
        use_case=case,
        df=history_df,
        model_alias="linreg",
        min_history=2,
        season_length=6,
        features=features,
        num_validation_windows=1,
    )
    monkeypatch.setattr(
        "mlkit.forecasting.tracking._log_forecast_figures", lambda *_args: None
    )
    config = tmp_path / "config.yaml"
    config.write_text("model_alias: linreg\n", encoding="utf-8")
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    path = tmp_path / "manifest.json"
    log_forecast(
        use_case=case,
        result=result,
        history_df=history_df,
        config_path=config,
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        manifest_path=path,
    )
    mlflow.set_tracking_uri(tracking_uri)
    manifest = ForecastingManifest.read(path)
    assert manifest.training.fourier == tuple(features.fourier)
    loaded = load_forecast_model(use_case=case, manifest=manifest)
    expected = predict_forecast(
        model=result.model,
        use_case=case,
        features=result.features,
        history_df=history_df,
        min_history=2,
        series_ids=result.series_ids,
        fitted_cutoff=result.cutoff,
    )
    pd.testing.assert_frame_equal(loaded.predict(history_df), expected)
    client = mlflow.MlflowClient()
    assert (
        client.get_run(manifest.run.run_id).data.tags["forecast_shap_status"]
        == "complete"
    )


@pytest.mark.integration
@pytest.mark.parametrize("register_model", [False, True])
def test_mlflow_forecast_roundtrip(
    tmp_path: Path,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    register_model: bool,
) -> None:
    features = ForecastFeatures.model_validate(
        {
            "lags": [1, 6, 12],
            "date_features": ["hour"],
            "lag_transforms": {
                "RollingMean": [{"lags": [1], "params": {"window_size": 4}}]
            },
            "target_transforms": [{"name": "LocalStandardScaler"}],
        }
    )
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=features,
        training_random_state=11,
        model_random_state=31,
    )
    result.early_stopping = {
        "enabled": True,
        "n_windows": 2,
        "best_iteration": 3,
        "n_estimators_cap": 10,
        "best_score": 1.25,
        "metric": "mae",
    }
    data = history_df.loc[history_df["time"] <= result.cutoff]
    config = tmp_path / "config.yaml"
    config.write_text("model_alias: linreg\n", encoding="utf-8")
    path = tmp_path / "manifest.json"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    log_forecast(
        use_case=forecast_case,
        result=result,
        history_df=data,
        config_path=config,
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        manifest_path=path,
        register_model=register_model,
    )
    mlflow.set_tracking_uri(tracking_uri)
    manifest = ForecastingManifest.read(path)
    client = mlflow.MlflowClient()
    params = client.get_run(manifest.run.run_id).data.params
    assert params["training_random_state"] == "11"
    assert params["model_random_state"] == "31"
    assert "random_state" not in result.model_config
    forecast_artifacts = client.list_artifacts(manifest.run.run_id, "forecast")
    forecast_paths = {artifact.path for artifact in forecast_artifacts}
    assert "forecast/window_metrics.json" in forecast_paths
    stopping = json.loads(
        Path(
            client.download_artifacts(
                manifest.run.run_id, "forecast/early_stopping.json"
            )
        ).read_text(encoding="utf-8")
    )
    assert stopping["best_iteration"] == 3
    figures = client.list_artifacts(manifest.run.run_id, "forecast/validation")
    assert {artifact.path for artifact in figures} == {
        f"forecast/validation/series_{index:04d}.png"
        for index in range(1, len(result.series_ids) + 1)
    }
    shap_artifacts = client.list_artifacts(manifest.run.run_id, "forecast/shap")
    assert {artifact.path for artifact in shap_artifacts} == {
        "forecast/shap/metadata.json",
        "forecast/shap/one_step_estimator.png",
    }
    shap_metadata = json.loads(
        Path(
            client.download_artifacts(
                manifest.run.run_id, "forecast/shap/metadata.json"
            )
        ).read_text(encoding="utf-8")
    )
    assert shap_metadata["explanation_target"] == "final_fitted_one_step_estimator"
    assert shap_metadata["output_scale"] == "mlforecast_target_transform_scale"
    assert (
        client.get_run(manifest.run.run_id).data.tags["forecast_shap_status"]
        == "complete"
    )
    assert manifest.model.model_name == "sample-forecast-model"
    assert (manifest.model.model_version is not None) == register_model
    card = Path(
        client.download_artifacts(manifest.run.run_id, "documentation/model_card.md")
    ).read_text(encoding="utf-8")
    facts = json.loads(
        Path(
            client.download_artifacts(
                manifest.run.run_id, "documentation/training_facts.json"
            )
        ).read_text(encoding="utf-8")
    )
    assert facts["run"]["id"] == manifest.run.run_id
    assert facts["model"]["uri"] == manifest.model.model_reference.model_uri
    assert facts["model"]["version"] == manifest.model.model_version
    assert facts["data"]["fitted_rows"] == len(data)
    assert facts["training"]["early_stopping"] == result.early_stopping
    assert facts["evaluation"]["metrics"] == result.metrics
    assert "| Validation Windows | 3 |" in card
    assert "| Step Size | 6 |" in card
    assert "| Refit Cadence | 1 |" in card
    assert "LocalStandardScaler" in card
    if register_model:
        version = client.get_model_version(
            manifest.model.model_name, str(manifest.model.model_version)
        )
        assert version.description == card
        loaded_model = load_forecast_model(use_case=forecast_case, manifest=manifest)
    else:
        assert "| Model Version | Not registered |" in card
        with patch.object(
            mlflow.MlflowClient, "get_model_version", side_effect=AssertionError
        ):
            loaded_model = load_forecast_model(
                use_case=forecast_case, manifest=manifest
            )
    assert (
        loaded_model.metadata.metadata["contract"]["prediction"]
        == manifest.to_dict()["prediction"]
    )
    fitted_scaler = result.model.ts.target_transforms[0].scaler_
    expected = predict_forecast(
        model=result.model,
        use_case=forecast_case,
        features=result.features,
        history_df=data,
        min_history=result.min_history,
        series_ids=result.series_ids,
        fitted_cutoff=result.cutoff,
    )
    pd.testing.assert_frame_equal(loaded_model.predict(data), expected)
    pd.testing.assert_frame_equal(loaded_model.predict(data), expected)
    with pytest.raises(ValueError, match="insufficient history"):
        loaded_model.predict(data.groupby("zone").tail(result.min_history - 1))
    assert result.model.ts.target_transforms[0].scaler_ is fitted_scaler
    pd.testing.assert_frame_equal(
        predict_forecast(
            model=result.model,
            use_case=forecast_case,
            features=result.features,
            history_df=data,
            min_history=result.min_history,
            series_ids=result.series_ids,
            fitted_cutoff=result.cutoff,
        ),
        expected,
    )
    with pytest.raises(ValueError, match="exactly"):
        loaded_model.predict(data.assign(weather=1))
    payload = json.loads(path.read_text())
    payload["prediction"]["min_history"] = 13
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="model prediction contract"):
        load_forecast_model(
            use_case=forecast_case,
            manifest=ForecastingManifest.read(path),
        )


@pytest.mark.integration
def test_forecast_card_uses_actual_facts_and_handles_optional_values(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    case = replace(
        forecast_case,
        description=None,
        target_type="count",
        dynamic_features=WeatherFeatures,
    )
    features = ForecastFeatures.model_validate(
        {
            "lags": [1],
            "fourier": [{"season_length": 12, "k": 2}],
            "target_transforms": [{"name": "LocalStandardScaler"}],
        }
    )
    result = train_forecast(
        use_case=case,
        df=history_df.assign(weather=10.0),
        model_alias="ridge",
        min_history=2,
        season_length=6,
        features=features,
        num_validation_windows=1,
        step_size=2,
        refit_every=None,
    )
    result.metrics["val_prediction_mase"] = None
    context = ForecastModelCardContext(
        result=result,
        run_id="run|1",
        run_name="run",
        run_start="start",
        model_uri="models:/example",
        model_name="model",
        model_version=None,
        dataset_name="data|<set>",
    )
    facts = forecast_training_facts(context)
    card = build_forecast_model_card(facts)
    assert facts["evaluation"]["num_windows"] == 1
    assert facts["evaluation"]["step_size"] == 2
    assert facts["evaluation"]["refit_every"] is None
    assert facts["evaluation"]["metrics"]["val_prediction_mase"] is None
    assert facts["data"]["fitted_rows"] == len(history_df)
    assert facts["training"]["early_stopping"] is None
    assert json.loads(json.dumps(facts, allow_nan=False)) == facts
    assert "| MLflow Run ID | run&#124;1 |" in card
    assert "| Dataset | data&#124;&lt;set&gt; |" in card
    assert "No description provided." in card
    assert "| Refit Cadence | First origin only |" in card
    assert "| MASE | N/A |" in card
    assert "weather" in card and "sin1_12" in card
    assert "Future values for all dynamic covariates are required" in card
    assert "Predictions are clipped to zero" in card
    assert "Tuning was not enabled." in card
    result.early_stopping = {
        "enabled": True,
        "n_windows": 2,
        "best_iteration": 3,
        "n_estimators_cap": 10,
        "metric": "mae",
    }
    result.tuning = ForecastTuningResult(
        best_params={"alpha": 0.1},
        best_score=1.5,
        metric="mae",
        n_trials=2,
        n_splits=2,
        random_state=11,
        model_random_state=31,
        cutoff="2025-01-01",
        early_stopping={"best_iteration": 3, "n_estimators_cap": 10},
    )
    tuned_facts = forecast_training_facts(context)
    assert tuned_facts["training"]["tuning"]["best_score"] == 1.5
    assert tuned_facts["training"]["tuning"]["early_stopping"]["best_iteration"] == 3
    card = build_forecast_model_card(tuned_facts)
    assert "alpha" in card
    assert "Best iteration" in card


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["card", "artifact", "description"])
def test_forecast_documentation_failure_does_not_publish_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    failure: str,
) -> None:
    result = train_forecast(
        use_case=forecast_case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
        num_validation_windows=1,
    )
    monkeypatch.setattr(
        "mlkit.forecasting.tracking._log_forecast_shap", lambda *_args: None
    )
    monkeypatch.setattr(
        "mlkit.forecasting.tracking._log_forecast_figures", lambda *_args: None
    )
    config = tmp_path / "config.yaml"
    config.write_text("model_alias: linreg\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("existing manifest", encoding="utf-8")
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    target = {
        "card": "mlkit.forecasting.tracking.build_forecast_model_card",
        "artifact": "mlkit.forecasting.tracking.mlflow.log_text",
        "description": "mlkit.forecasting.tracking.ModelRegistry.update_model_description",
    }[failure]
    with (
        patch(target, side_effect=ValueError("documentation failed")),
        pytest.raises(ValueError, match="documentation failed"),
    ):
        log_forecast(
            use_case=forecast_case,
            result=result,
            history_df=history_df,
            config_path=config,
            tracking_uri=tracking_uri,
            artifact_dir=tmp_path / "artifacts",
            manifest_path=manifest_path,
            register_model=True,
        )
    assert manifest_path.read_text(encoding="utf-8") == "existing manifest"
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(f"{forecast_case.name}-forecasting")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"


@pytest.mark.integration
def test_log_forecast_rejects_changed_prediction_contract(
    tmp_path: Path,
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
    with pytest.raises(ValueError, match="use case contract"):
        log_forecast(
            use_case=replace(forecast_case, horizon=forecast_case.horizon + 1),
            result=result,
            history_df=history_df,
            config_path=tmp_path / "config.yaml",
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            artifact_dir=tmp_path / "artifacts",
            manifest_path=tmp_path / "manifest.json",
        )
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.integration
def test_log_forecast_omits_undefined_numeric_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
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
    result.metrics["val_prediction_mase"] = None
    caplog.set_level(logging.WARNING, logger="mlkit.tracking.forecasting")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model_alias: linreg\n", encoding="utf-8")

    with patch("mlkit.forecasting.tracking.mlflow.log_metrics") as log_metrics:
        log_forecast(
            use_case=forecast_case,
            result=result,
            history_df=history_df.loc[history_df["time"] <= result.cutoff],
            config_path=config_path,
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            artifact_dir=tmp_path / "artifacts",
            manifest_path=tmp_path / "manifest.json",
        )

    logged = log_metrics.call_args.kwargs["metrics"]
    assert "val_prediction_mase" not in logged
    assert "val_prediction_mae" in logged
    assert "val_prediction_mase" in caplog.text


@pytest.mark.integration
def test_failed_forecast_run_does_not_publish_manifest(
    tmp_path: Path,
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
    config = tmp_path / "config.yaml"
    config.write_text("model_alias: linreg\n", encoding="utf-8")
    path = tmp_path / "manifest.json"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    with (
        patch.object(
            ForecastingManifest, "serialize", side_effect=ValueError("invalid")
        ),
        pytest.raises(ValueError, match="invalid"),
    ):
        log_forecast(
            use_case=forecast_case,
            result=result,
            history_df=history_df.loc[history_df["time"] <= result.cutoff],
            config_path=config,
            tracking_uri=tracking_uri,
            artifact_dir=tmp_path / "artifacts",
            manifest_path=path,
        )
    assert not path.exists()


@pytest.mark.integration
def test_plot_forecast_series_separates_overlapping_windows(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    history = history_df.groupby("zone", sort=False).head(30)
    result = train_forecast(
        use_case=forecast_case,
        df=history,
        model_alias="linreg",
        min_history=12,
        season_length=12,
        features=forecast_features,
        num_validation_windows=2,
        step_size=2,
    )
    figure = _plot_forecast_series(forecast_case, result, history, "a")
    windows = list(result.predictions.query("zone == 'a'").groupby("origin"))
    assert result.season_length == 12
    assert len(figure.axes) == 2
    assert "zone: a" in figure._suptitle.get_text()
    history_lengths = []
    for axis, (origin, window) in zip(figure.axes, windows, strict=True):
        assert pd.Timestamp(origin).isoformat() in axis.get_title()
        observed = history.query("zone == 'a' and time <= @origin").tail(24)
        history_lengths.append(len(observed))
        expected_actual = np.concatenate([observed["target"], window["target"]])
        lines = {line.get_label(): line for line in axis.lines}
        actual = np.asarray(lines["target"].get_ydata(), dtype=float)
        np.testing.assert_array_equal(actual[np.isfinite(actual)], expected_actual)
        for label in ("prediction", "baseline"):
            values = np.asarray(lines[label].get_ydata(), dtype=float)
            np.testing.assert_allclose(values[np.isfinite(values)], window[label])
        assert any(
            line.get_linestyle() == "--" and pd.Timestamp(line.get_xdata()[0]) == origin
            for line in axis.lines
        )
    assert history_lengths == [22, 24]


@pytest.mark.integration
def test_single_step_forecasts_are_visible(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
) -> None:
    case = replace(forecast_case, horizon=1)
    result = train_forecast(
        use_case=case,
        df=history_df,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
        num_validation_windows=1,
    )
    figure = _plot_forecast_series(case, result, history_df, "a")
    lines = {line.get_label(): line for line in figure.axes[0].lines}
    assert lines["prediction"].get_marker() != "None"
    assert lines["baseline"].get_marker() != "None"


@pytest.mark.integration
@pytest.mark.parametrize("failure_stage", ["plot", "log"])
def test_log_figures_continues_after_failure_and_uses_safe_paths(
    caplog: pytest.LogCaptureFixture,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    forecast_features: ForecastFeatures,
    failure_stage: str,
) -> None:
    history = history_df.copy()
    history["zone"] = history["zone"].replace({"a": "../a", "b": "a/b"})
    result = train_forecast(
        use_case=forecast_case,
        df=history,
        model_alias="linreg",
        min_history=12,
        season_length=6,
        features=forecast_features,
        num_validation_windows=1,
    )
    caplog.set_level(logging.WARNING, logger="mlkit.tracking.forecasting")
    plot_effect = (
        [ValueError("cannot create figure"), DEFAULT, DEFAULT]
        if failure_stage == "plot"
        else None
    )
    log_effect = (
        [OSError("cannot write figure"), None, None] if failure_stage == "log" else None
    )
    with (
        patch(
            "mlkit.forecasting.tracking._plot_forecast_series",
            wraps=_plot_forecast_series,
            side_effect=plot_effect,
        ),
        patch(
            "mlkit.forecasting.tracking.mlflow.log_figure",
            side_effect=log_effect,
        ) as log_figure,
    ):
        _log_forecast_figures(forecast_case, result, history)

    first_logged = 2 if failure_stage == "plot" else 1
    assert [item.kwargs["artifact_file"] for item in log_figure.call_args_list] == [
        f"forecast/validation/series_{index:04d}.png"
        for index in range(first_logged, 4)
    ]
    assert all(
        item.kwargs["save_kwargs"] == {"bbox_inches": "tight"}
        for item in log_figure.call_args_list
    )
    assert "Could not log validation figure" in caplog.text
    assert (
        "cannot create figure" if failure_stage == "plot" else "cannot write figure"
    ) in caplog.text


@pytest.mark.integration
def test_log_forecast_shap_records_failure_without_raising(
    caplog: pytest.LogCaptureFixture,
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
        training_random_state=17,
    )
    caplog.set_level(logging.ERROR, logger="mlkit.tracking.forecasting")
    with (
        patch(
            "mlkit.forecasting.tracking.shap_beeswarm_regressor",
            side_effect=ValueError("cannot explain estimator"),
        ) as explain,
        patch("mlkit.forecasting.tracking.mlflow.set_tag") as set_tag,
        patch("mlkit.forecasting.tracking.mlflow.log_dict") as log_dict,
    ):
        _log_forecast_shap(
            result=result,
            history_df=history_df,
            use_case=forecast_case,
        )

    assert explain.call_args.kwargs["random_state"] == 17
    set_tag.assert_called_once_with("forecast_shap_status", "failed")
    log_dict.assert_called_once_with(
        {"failed": ["one-step estimator"]},
        artifact_file="forecast/shap/failures.json",
    )
    assert "cannot explain estimator" in caplog.text
