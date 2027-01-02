"""Test forecasting window plots."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from mlkit.config import RuntimeSettings
from mlkit.config.forecasting import ForecastFeatures
from mlkit.data.storage import write_parquet_dataset
from mlkit.forecasting import window_plot
from mlkit.forecasting.config import (
    ForecastConfig,
    ForecastModelConfig,
    ForecastSettings,
)
from mlkit.use_cases import ForecastingUseCase


def test_show_validation_windows_requires_interactive_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fig = plt.figure()
    try:
        monkeypatch.setattr(fig.canvas, "required_interactive_framework", None)
        with pytest.raises(RuntimeError, match="interactive Matplotlib backend"):
            window_plot.show_validation_windows(
                window_plot.ValidationWindowPlot(
                    figure=fig,
                    series="a",
                    windows=(),
                    feature_history=window_plot.FeatureHistory(1, 1),
                    configured_min_history=1,
                    available_history=0,
                    required_training_history=2,
                    required_tuning_history=None,
                    hypothetical_horizon=False,
                    issues=(),
                )
            )
    finally:
        plt.close(fig)


def test_plot_validation_windows_builds_layout_and_report(
    tmp_path,
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
) -> None:
    settings = RuntimeSettings(project_root=tmp_path)
    write_parquet_dataset(
        df=history_df,
        dataset_name="prepared",
        timestamp_column="time",
        settings=settings,
    )
    config = ForecastConfig(
        use_case="sample",
        model=ForecastModelConfig(model_alias="linreg"),
        forecast=ForecastSettings(
            min_history=12,
            season_length=6,
            num_validation_windows=2,
            step_size=6,
            features=ForecastFeatures(lags=[1]),
        ),
    )

    result = window_plot.plot_validation_windows(
        dataset_name="prepared",
        use_case=forecast_case,
        config=config,
        settings=settings,
    )

    assert result.series == "a"
    assert len(result.windows) == 2
    assert result.windows[0].start == pd.Timestamp("2020-01-01 14:40")
    report = window_plot.format_window_report(result)
    assert "Series: a" in report
    assert "Window 1:" in report
    plt.close(result.figure)
