from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import yaml

import mlkit.forecast_windows as windows
from mlkit import cli
from mlkit.config.settings import RuntimeSettings
from mlkit.data.storage import write_parquet_dataset
from mlkit.forecasting.config import ForecastConfig
from mlkit.use_cases import ForecastingUseCase


@pytest.fixture
def window_config() -> ForecastConfig:
    return ForecastConfig.model_validate(
        {
            "use_case": "sample",
            "model": {"model_alias": "linreg"},
            "forecast": {
                "min_history": 3,
                "season_length": 6,
                "num_validation_windows": 3,
                "step_size": 2,
                "features": {"lags": [3]},
            },
        }
    )


@pytest.fixture
def prepared(tmp_path: Path, history_df: pd.DataFrame) -> RuntimeSettings:
    settings = RuntimeSettings(project_root=tmp_path)
    write_parquet_dataset(history_df, "history", "time", settings=settings)
    return settings


@pytest.mark.integration
def test_plot_windows_uses_actual_grid_and_overlaps(
    forecast_case: ForecastingUseCase,
    window_config: ForecastConfig,
    prepared: RuntimeSettings,
) -> None:
    result = windows.plot_validation_windows(
        "history", forecast_case, window_config, series="b", settings=prepared
    )
    try:
        assert result.series == "b"
        assert [window.start_index for window in result.windows] == [90, 92, 94]
        assert result.windows[0].origin == pd.Timestamp("2020-01-01 14:50")
        assert result.windows[-1].end == pd.Timestamp("2020-01-01 16:30")
        assert result.available_history == 90
        assert result.feature_history.minimum == 3
        assert not result.issues
        assert len(result.figure.axes[0].patches) == 3
        assert plt.fignum_exists(result.figure.number)
    finally:
        plt.close(result.figure)


@pytest.mark.integration
def test_plot_insufficient_history_and_tuning(
    forecast_case: ForecastingUseCase,
    window_config: ForecastConfig,
    prepared: RuntimeSettings,
) -> None:
    config = window_config.model_copy(
        update={
            "tuning": window_config.tuning.__class__(
                enabled=True, n_splits=2, metric="mae"
            )
        }
    )
    result = windows.plot_validation_windows(
        "history",
        forecast_case,
        config,
        horizon=8,
        step_size=5,
        num_validation_windows=3,
        start="2020-01-01 00:00",
        end="2020-01-01 01:30",
        settings=prepared,
    )
    try:
        assert result.series == "a"
        assert result.hypothetical_horizon
        assert [window.start_index for window in result.windows] == [-8, -3, 2]
        assert [window.start is None for window in result.windows] == [
            True,
            True,
            False,
        ]
        assert result.available_history is None
        assert result.required_training_history == 6
        assert result.required_tuning_history == 19
        assert len(result.issues) == 3
        assert len(result.figure.axes[0].patches) == 1
        assert "hypothetical" in windows.format_window_report(result)
    finally:
        plt.close(result.figure)


@pytest.mark.integration
def test_plot_respects_config_date_range_and_exact_history_guard(
    forecast_case: ForecastingUseCase,
    window_config: ForecastConfig,
    prepared: RuntimeSettings,
) -> None:
    config = window_config.model_copy(
        update={
            "training": window_config.training.model_copy(
                update={"start": "2020-01-01", "end": "2020-01-01"}
            )
        }
    )
    result = windows.plot_validation_windows(
        "history",
        forecast_case,
        config,
        horizon=6,
        step_size=6,
        num_validation_windows=1,
        settings=prepared,
    )
    try:
        assert result.available_history == 94
        assert result.windows[0].end == pd.Timestamp("2020-01-01 16:30")
        assert not result.issues
    finally:
        plt.close(result.figure)
    exact = windows.plot_validation_windows(
        "history",
        forecast_case,
        config,
        start="2020-01-01 00:00",
        end="2020-01-01 01:50",
        step_size=6,
        num_validation_windows=1,
        settings=prepared,
    )
    try:
        assert exact.available_history == exact.required_training_history == 6
        assert not exact.issues
    finally:
        plt.close(exact.figure)


@pytest.mark.integration
def test_plot_rejects_missing_series_and_mismatched_grid(
    forecast_case: ForecastingUseCase,
    window_config: ForecastConfig,
    prepared: RuntimeSettings,
    tmp_path: Path,
    history_df: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="Unknown forecast series"):
        windows.plot_validation_windows(
            "history", forecast_case, window_config, series="z", settings=prepared
        )
    shorter = history_df.loc[
        ~(
            (history_df["zone"] == "b")
            & (history_df["time"] == history_df["time"].min())
        )
    ]
    other = RuntimeSettings(project_root=tmp_path / "other")
    write_parquet_dataset(shorter, "history", "time", settings=other)
    with pytest.raises(ValueError, match="common series timestamp grid"):
        windows.plot_validation_windows(
            "history", forecast_case, window_config, settings=other
        )


@pytest.mark.integration
def test_cli_plots_and_reports_insufficient_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    forecast_case: ForecastingUseCase,
    prepared: RuntimeSettings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "params.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "use_case": "sample",
                "model": {"model_alias": "linreg"},
                "forecast": {
                    "min_history": 3,
                    "season_length": 6,
                    "features": {"lags": [3]},
                },
            }
        )
    )
    monkeypatch.setattr(cli, "RuntimeSettings", lambda: prepared)
    monkeypatch.setattr(windows, "get_forecasting_use_case", lambda _: forecast_case)
    shown = []
    monkeypatch.setattr(
        windows, "show_validation_windows", lambda result: shown.append(result)
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "forecast-plot-windows",
                "--config",
                str(config_path),
                "--dataset-name",
                "history",
                "--start",
                "2020-01-01",
                "--end",
                "2020-01-01 01:30",
                "--horizon",
                "8",
                "--step-size",
                "5",
                "--num-validation-windows",
                "3",
                "--series",
                "b",
            ]
        )
    try:
        assert exc.value.code == 1
        assert shown[0].series == "b"
        assert "Feature min_history: 3" in capsys.readouterr().out
    finally:
        plt.close(shown[0].figure)


@pytest.mark.unit
def test_show_requires_interactive_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    fig = plt.figure()
    try:
        monkeypatch.setattr(fig.canvas, "required_interactive_framework", None)
        with pytest.raises(RuntimeError, match="interactive Matplotlib backend"):
            windows.show_validation_windows(
                windows.ValidationWindowPlot(
                    fig, "a", (), windows.FeatureHistory(1, 1), 1, 0, 2, None, False, ()
                )
            )
    finally:
        plt.close(fig)
