"""Contracts for forecasting datasets and prediction histories."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset


@dataclass(frozen=True)
class ForecastingUseCase:
    """Describe the data and prediction contract of a forecasting task.

    Args:
        name: Unique use-case name.
        description: Optional use-case description.
        series_column: Series identifier column.
        time_column: Timestamp column.
        target_column: Observed target column.
        frequency: Fixed sampling frequency.
        horizon: Number of time steps to predict.
    """

    name: str
    description: str | None
    series_column: str
    time_column: str
    target_column: str
    frequency: str
    horizon: int

    def __post_init__(self) -> None:
        names = (self.name, self.series_column, self.time_column, self.target_column)
        if any(not isinstance(value, str) or not value.strip() for value in names):
            raise ValueError("Forecasting name and column names must be nonempty.")
        if len(set(names[1:])) != 3:
            raise ValueError("Series, time and target columns must be distinct.")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("Forecast horizon must be a positive integer.")
        if not isinstance(self.frequency, str):
            raise TypeError("Frequency must be a positive fixed offset string.")
        try:
            offset = to_offset(self.frequency)
            if offset is None or offset.nanos <= 0:
                raise ValueError("Frequency must be a positive fixed offset.")
        except (TypeError, ValueError) as exc:
            raise ValueError("Frequency must be a positive fixed offset.") from exc

    def validate(self, frame: pd.DataFrame, *, min_history: int = 1) -> pd.DataFrame:
        """Validate a regular, timezone-naive long-format history.

        Args:
            frame: Observed series with exactly the configured columns.
            min_history: Minimum number of observations in each series.

        Returns:
            A validated copy ordered by series and timestamp.

        Raises:
            ValueError: If the input violates the forecasting contract.
        """
        columns = [self.series_column, self.time_column, self.target_column]
        if not frame.columns.is_unique or set(frame.columns) != set(columns):
            raise ValueError(f"Forecast history must contain exactly {columns}.")
        if frame.empty or frame[columns].isna().any().any():
            raise ValueError("Forecast history must be nonempty and contain no nulls.")
        if (
            not frame[self.series_column]
            .map(lambda value: isinstance(value, str) and bool(value.strip()))
            .all()
        ):
            raise ValueError("Forecast series IDs must be nonempty strings.")
        if type(min_history) is not int or min_history < 1:
            raise ValueError("Minimum history must be a positive integer.")

        result = frame.loc[:, columns].copy()

        try:
            timestamps = pd.to_datetime(result[self.time_column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Forecast timestamps must be valid and timezone-naive."
            ) from exc
        if not pd.api.types.is_datetime64_dtype(timestamps.dtype):
            raise ValueError("Forecast timestamps must be timezone-naive.")
        result[self.time_column] = timestamps.astype("datetime64[ns]")

        try:
            targets = pd.to_numeric(result[self.target_column], errors="raise")
            finite = np.isfinite(targets.to_numpy(dtype=float))
        except (TypeError, ValueError) as exc:
            raise ValueError("Forecast targets must be finite numbers.") from exc
        if not finite.all():
            raise ValueError("Forecast targets must be finite numbers.")
        result[self.target_column] = targets

        if result.duplicated([self.series_column, self.time_column]).any():
            raise ValueError("Forecast history has duplicate series timestamps.")
        offset = to_offset(self.frequency)
        for series, group in result.groupby(self.series_column, sort=False):
            times = group[self.time_column]
            if len(group) < min_history:
                raise ValueError(f"Series {series!r} has insufficient history.")
            if not times.is_monotonic_increasing:
                raise ValueError(f"Series {series!r} timestamps are not increasing.")
            if (
                not times.diff()
                .iloc[1:]
                .eq(pd.Timedelta(offset.nanos, unit="ns"))
                .all()
            ):
                raise ValueError(
                    f"Series {series!r} has a timestamp gap or off-grid value."
                )

        return result.sort_values([self.series_column, self.time_column]).reset_index(
            drop=True
        )
