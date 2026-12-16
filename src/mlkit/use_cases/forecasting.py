"""Contracts for forecasting datasets and prediction histories."""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset


@dataclass(frozen=True)
class ForecastingUseCase:
    """Describe the data and model configuration of a forecasting task.

    Args:
        name: Unique use-case name.
        description: Optional use-case description.
        series_column: Series identifier column.
        time_column: Timestamp column.
        target_column: Observed target column.
        horizon: Number of time steps to predict.
        min_history: Required observations per series at prediction time.
        mlforecast_params: MLForecast frequency, feature and transform options.
    """

    name: str
    description: str | None
    series_column: str
    time_column: str
    target_column: str
    horizon: int
    min_history: int
    mlforecast_params: dict[str, Any]

    def __post_init__(self) -> None:
        names = (self.name, self.series_column, self.time_column, self.target_column)
        if any(not isinstance(value, str) or not value.strip() for value in names):
            raise ValueError("Forecasting name and column names must be nonempty.")
        if len(set(names[1:])) != 3:
            raise ValueError("Series, time and target columns must be distinct.")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("Forecast horizon must be a positive integer.")
        if type(self.min_history) is not int or self.min_history < 1:
            raise ValueError("Minimum forecast history must be a positive integer.")
        if not isinstance(self.mlforecast_params, dict):
            raise TypeError("MLForecast parameters must be a dictionary.")
        allowed = {
            "freq",
            "lags",
            "date_features",
            "lag_transforms",
            "target_transforms",
        }
        if set(self.mlforecast_params) - allowed:
            raise ValueError("MLForecast parameters contain unsupported keys.")
        frequency = self.mlforecast_params.get("freq")
        if frequency is None:
            raise ValueError("Frequency must be a positive fixed offset.")
        if not isinstance(frequency, str):
            raise TypeError("Frequency must be a positive fixed offset string.")
        try:
            offset = to_offset(frequency)
            if offset is None or offset.nanos <= 0:
                raise ValueError("Frequency must be a positive fixed offset.")
        except (TypeError, ValueError) as exc:
            raise ValueError("Frequency must be a positive fixed offset.") from exc
        params = dict(self.mlforecast_params)
        lags = params.get("lags")
        if lags is not None:
            if not isinstance(lags, Iterable) or isinstance(lags, (str, bytes, dict)):
                raise ValueError("Forecast lags must be positive integers.")
            lags = list(lags)
            if any(type(lag) is not int or lag < 1 for lag in lags):
                raise ValueError("Forecast lags must be positive integers.")
            params["lags"] = lags
        features = params.get("date_features")
        if features is not None:
            if not isinstance(features, Iterable) or isinstance(
                features, (str, bytes, dict)
            ):
                raise ValueError("Date features must be an iterable of features.")
            params["date_features"] = list(features)
            if any(
                not isinstance(feature, str) and not callable(feature)
                for feature in params["date_features"]
            ):
                raise ValueError("Date features must be strings or callables.")
        transforms = params.get("lag_transforms")
        if transforms is not None and (
            not isinstance(transforms, dict)
            or any(type(lag) is not int or lag < 1 for lag in transforms)
        ):
            raise ValueError("Lag transform keys must be positive integers.")
        known_lags = list(lags or ()) + list(transforms or {})
        if known_lags and self.min_history < max(known_lags):
            raise ValueError("Minimum forecast history must cover configured lags.")
        object.__setattr__(self, "mlforecast_params", deepcopy(params))

    @property
    def frequency(self) -> str:
        """Return the single configured sampling frequency."""
        return self.mlforecast_params["freq"]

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
