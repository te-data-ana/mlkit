"""Plot prospective forecast-validation windows without fitting a model."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.figure import Figure
from pandas.tseries.frequencies import to_offset

from mlkit.config.settings import RuntimeSettings
from mlkit.forecasting.config import ForecastConfig
from mlkit.forecasting.data import read_forecast_history
from mlkit.forecasting.windows import (
    FeatureHistory,
    feature_history,
    validation_window_starts,
)
from mlkit.use_cases import ForecastingUseCase, get_forecasting_use_case


@dataclass(frozen=True)
class ValidationWindow:
    """A validation window; timestamps are absent when it is outside the data."""

    number: int
    start_index: int
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    origin: pd.Timestamp | None


@dataclass(frozen=True)
class ValidationWindowPlot:
    """Figure and history analysis for a prospective validation layout."""

    figure: Figure
    series: str
    windows: tuple[ValidationWindow, ...]
    feature_history: FeatureHistory
    configured_min_history: int
    available_history: int | None
    required_training_history: int
    required_tuning_history: int | None
    hypothetical_horizon: bool
    issues: tuple[str, ...]


def plot_validation_windows(
    dataset_name: str,
    use_case: ForecastingUseCase,
    config: ForecastConfig,
    *,
    start: str | None = None,
    end: str | None = None,
    horizon: int | None = None,
    step_size: int | None = None,
    num_validation_windows: int | None = None,
    series: str | None = None,
    settings: RuntimeSettings | None = None,
) -> ValidationWindowPlot:
    """Plot validation windows and analyze history for a prepared dataset.

    Args:
        dataset_name: Prepared dataset name under the configured data directory.
        use_case: Registered forecasting contract for the dataset.
        config: Forecast training configuration for the use case.
        start: Inclusive range start, paired with ``end``; defaults to config.
        end: Inclusive range end; date-only strings include the entire day.
        horizon: Window length, defaulting to the use-case horizon.
        step_size: Distance between window starts, defaulting to config or horizon.
        num_validation_windows: Window count, defaulting to config.
        series: Series to plot; the first sorted ID is used by default.
        settings: Optional data-directory settings.

    Returns:
        A figure, window boundaries and history/readiness information.

    Raises:
        ValueError: If the input, configuration or time grid is invalid.
    """
    if config.use_case != use_case.name:
        raise ValueError("Configuration and forecasting use case do not match.")
    if (start is None) != (end is None):
        raise ValueError("'start' and 'end' must be provided together.")
    if start is None:
        start, end = config.training.start, config.training.end
    h = use_case.horizon if horizon is None else horizon
    step = config.forecast.step_size if step_size is None else step_size
    if step is None:
        step = h
    count = (
        config.forecast.num_validation_windows
        if num_validation_windows is None
        else num_validation_windows
    )
    validation_window_starts(0, h, count, step)

    frame = read_forecast_history(
        dataset_name, use_case, start=start, end=end, settings=settings
    )
    frame = use_case.validate(frame)
    series_col, time_col = use_case.series_column, use_case.time_column
    groups = list(frame.groupby(series_col, sort=True))
    grid = pd.DatetimeIndex(groups[0][1][time_col])
    if any(
        not pd.DatetimeIndex(group[time_col]).equals(grid) for _, group in groups[1:]
    ):
        raise ValueError("Forecast training requires a common series timestamp grid.")
    ids = [name for name, _ in groups]
    chosen = ids[0] if series is None else series
    if chosen not in ids:
        raise ValueError(f"Unknown forecast series {chosen!r}. Available: {ids!r}.")
    selected = frame.loc[frame[series_col] == chosen]
    starts = validation_window_starts(len(grid), h, count, step)
    frequency = pd.Timedelta(to_offset(use_case.frequency).nanos, unit="ns")
    windows = tuple(
        ValidationWindow(
            number=index + 1,
            start_index=position,
            start=grid[position] if position >= 0 else None,
            end=grid[position + h - 1] if position >= 0 else None,
            origin=grid[position] - frequency if position >= 0 else None,
        )
        for index, position in enumerate(starts)
    )
    history = feature_history(config.forecast.features)
    required = max(config.forecast.min_history + 1, config.forecast.season_length)
    tuning_required = (
        required + h + (config.tuning.n_splits - 1) * step
        if config.tuning.enabled
        else None
    )
    available = starts[0] if starts[0] >= 0 else None
    issues = []
    if available is None:
        issues.append("At least one validation window starts before the selected data.")
    if starts[0] < required:
        issues.append(f"Training requires {required} observations before window 1.")
    if tuning_required is not None and starts[0] < tuning_required:
        issues.append(
            f"Tuning requires {tuning_required} observations before window 1."
        )

    fig, ax = plt.subplots(figsize=(16, 5), constrained_layout=True)
    ax.plot(
        selected[time_col],
        selected[use_case.target_column],
        label=use_case.target_column,
    )
    colors = plt.get_cmap("tab10")
    for window in windows:
        if window.start is not None and window.end is not None:
            ax.axvspan(
                window.start,
                window.end + frequency,
                color=colors((window.number - 1) % 10),
                alpha=0.25,
                label=f"Window {window.number}",
            )
    ax.set_title(f"{series_col}: {chosen}")
    ax.set_xlabel(time_col)
    ax.set_ylabel(use_case.target_column)
    ax.legend()
    return ValidationWindowPlot(
        figure=fig,
        series=chosen,
        windows=windows,
        feature_history=history,
        configured_min_history=config.forecast.min_history,
        available_history=available,
        required_training_history=required,
        required_tuning_history=tuning_required,
        hypothetical_horizon=h != use_case.horizon,
        issues=tuple(issues),
    )


def plot_forecast_windows_job(
    config_path: Path,
    dataset_name: str,
    *,
    start: str | None = None,
    end: str | None = None,
    horizon: int | None = None,
    step_size: int | None = None,
    num_validation_windows: int | None = None,
    series: str | None = None,
    settings: RuntimeSettings | None = None,
) -> ValidationWindowPlot:
    """Load a forecast configuration and plot its prospective windows.

    Args:
        config_path: Forecast training YAML path.
        dataset_name: Prepared dataset name.
        start: Inclusive start override.
        end: Inclusive end override.
        horizon: Optional horizon override.
        step_size: Optional step-size override.
        num_validation_windows: Optional number of windows.
        series: Optional series ID.
        settings: Optional data-directory settings.

    Returns:
        The figure and analysis; the caller owns the figure.
    """
    config = ForecastConfig.model_validate(
        yaml.safe_load(config_path.read_text(encoding="utf-8"))
    )
    return plot_validation_windows(
        dataset_name,
        get_forecasting_use_case(config.use_case),
        config,
        start=start,
        end=end,
        horizon=horizon,
        step_size=step_size,
        num_validation_windows=num_validation_windows,
        series=series,
        settings=settings,
    )


def format_window_report(result: ValidationWindowPlot) -> str:
    """Format the result for a human-readable CLI report.

    Args:
        result: Computed window layout and history diagnostics.

    Returns:
        A multiline report describing the windows and any history issues.
    """
    history = result.feature_history
    lines = [f"Series: {result.series}"]
    if result.hypothetical_horizon:
        lines.append("Horizon differs from the use case: layout is hypothetical.")
    if history.minimum is None:
        lines.append(
            f"Feature min_history: unknown (lower bound {history.lower_bound}); "
            + "; ".join(history.unknown_reasons)
        )
    else:
        lines.append(f"Feature min_history: {history.minimum}")
    lines.extend(
        [
            f"Configured min_history: {result.configured_min_history}",
            "Available history before window 1: "
            + (
                str(result.available_history)
                if result.available_history is not None
                else "unknown"
            ),
            f"Training guard before window 1: {result.required_training_history}",
        ]
    )
    if result.configured_min_history < history.lower_bound:
        lines.append("Configured min_history is below the feature-history lower bound.")
    if result.required_tuning_history is not None:
        lines.append(f"Tuning guard before window 1: {result.required_tuning_history}")
    for window in result.windows:
        if window.start is None:
            lines.append(f"Window {window.number}: outside selected data")
        else:
            lines.append(
                f"Window {window.number}: {window.start} to {window.end}; "
                f"origin {window.origin}"
            )
    lines.extend(f"Insufficient history: {issue}" for issue in result.issues)
    return "\n".join(lines)


def show_validation_windows(result: ValidationWindowPlot) -> None:
    """Display a window plot or report that an interactive backend is missing.

    Args:
        result: Window plot containing the figure to display.

    Raises:
        RuntimeError: If the figure does not use an interactive backend.
    """
    if result.figure.canvas.required_interactive_framework is None:
        raise RuntimeError(
            "An interactive Matplotlib backend is required to show validation windows."
        )
    plt.show()
