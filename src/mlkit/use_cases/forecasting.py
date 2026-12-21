"""Contracts for forecasting datasets and prediction histories."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

ForecastTargetType = Literal["continuous", "nonnegative_continuous", "count"]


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
        dynamic_features: Numeric covariates part of historical data and required input for predictions.
        target_type: Domain of observed targets and forecast predictions.
    """

    name: str
    description: str | None
    series_column: str
    time_column: str
    target_column: str
    frequency: str
    horizon: int
    dynamic_features: tuple[str, ...] = ()
    target_type: ForecastTargetType = "continuous"

    def __post_init__(self) -> None:
        names = (self.name, self.series_column, self.time_column, self.target_column)
        if any(not isinstance(value, str) or not value.strip() for value in names):
            raise ValueError("Forecasting name and column names must be nonempty.")
        if len(set(names[1:])) != 3:
            raise ValueError("Series, time and target columns must be distinct.")
        if (
            not isinstance(self.dynamic_features, tuple)
            or any(
                not isinstance(value, str) or not value.strip()
                for value in self.dynamic_features
            )
            or len({*names[1:], *self.dynamic_features})
            != 3 + len(self.dynamic_features)
        ):
            raise ValueError("Dynamic feature names must be distinct nonempty strings.")
        if not isinstance(self.target_type, str) or self.target_type not in (
            "continuous",
            "nonnegative_continuous",
            "count",
        ):
            raise ValueError("Invalid forecast target type.")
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
            frame: Observed series with configured columns and dynamic features.
            min_history: Minimum number of observations in each series.

        Returns:
            A validated copy ordered by series and timestamp.

        Raises:
            ValueError: If the input violates the forecasting contract.
        """
        columns = [
            self.series_column,
            self.time_column,
            self.target_column,
            *self.dynamic_features,
        ]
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
        if self.target_type == "count" and (
            (targets < 0).any() or (targets % 1 != 0).any()
        ):
            raise ValueError("Forecast targets must be non-negative integers.")
        if self.target_type == "nonnegative_continuous" and (targets < 0).any():
            raise ValueError("Forecast targets must be non-negative.")
        result[self.target_column] = targets
        for column in self.dynamic_features:
            try:
                values = pd.to_numeric(result[column], errors="raise")
                if not np.isfinite(values.to_numpy(dtype=float)).all():
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Forecast feature {column!r} must be finite numeric."
                ) from exc
            result[column] = values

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

    def validate_future(
        self, frame: pd.DataFrame, *, series_ids: tuple[str, ...], cutoff: pd.Timestamp
    ) -> pd.DataFrame:
        """Validate future dynamic features for every series and forecast step.

        Args:
            frame: Future covariates.
            series_ids: Series to cover.
            cutoff: Last observed timestamp.

        Returns:
            Validated future covariates.

        Raises:
            ValueError: If future covariates are invalid.
        """
        columns = [self.series_column, self.time_column, *self.dynamic_features]
        if (
            not self.dynamic_features
            or not frame.columns.is_unique
            or set(frame.columns) != set(columns)
        ):
            raise ValueError(f"Future covariates must contain exactly {columns}.")
        result = frame.loc[:, columns].copy()
        result[self.time_column] = pd.to_datetime(
            result[self.time_column], errors="raise"
        )
        if not pd.api.types.is_datetime64_dtype(result[self.time_column].dtype):
            raise ValueError("Future covariate timestamps must be timezone-naive.")
        expected = pd.MultiIndex.from_product(
            [
                series_ids,
                pd.date_range(
                    start=cutoff + to_offset(self.frequency),
                    periods=self.horizon,
                    freq=self.frequency,
                ),
            ],
            names=columns[:2],
        )
        actual = pd.MultiIndex.from_frame(result[columns[:2]])
        if (
            actual.has_duplicates
            or len(actual) != len(expected)
            or not actual.difference(expected).empty
        ):
            raise ValueError(
                "Future covariates must cover exactly the forecast horizon."
            )
        for column in self.dynamic_features:
            try:
                values = pd.to_numeric(result[column], errors="raise")
                if not np.isfinite(values.to_numpy(dtype=float)).all():
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Future covariate {column!r} must be finite numeric."
                ) from exc
            result[column] = values
        return result.sort_values(columns[:2]).reset_index(drop=True)
