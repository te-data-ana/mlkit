"""Contracts for forecasting datasets and prediction histories."""

from dataclasses import dataclass
from fractions import Fraction
from types import GenericAlias
from typing import Literal

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from pydantic import BaseModel, TypeAdapter

from mlkit.use_cases._validation import normalized_chunks, validate_records

ForecastTargetType = Literal["continuous", "nonnegative_continuous", "count"]


@dataclass(frozen=True)
class FourierSpec:
    """Configure a Fourier season length and harmonic order in observations."""

    season_length: int
    k: int

    def __post_init__(self) -> None:
        if (
            type(self.season_length) is not int
            or type(self.k) is not int
            or self.k < 1
            or 2 * self.k >= self.season_length
        ):
            raise ValueError(
                "Fourier requires positive integers and 2*k < season_length."
            )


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
        dynamic_features: Schema for numeric historical and future covariates.
        target_type: Domain of observed targets and forecast predictions.
        fourier: Optional Fourier seasonal specifications.
    """

    name: str
    description: str | None
    series_column: str
    time_column: str
    target_column: str
    frequency: str
    horizon: int
    dynamic_features: type[BaseModel] | None = None
    target_type: ForecastTargetType = "continuous"
    fourier: tuple[FourierSpec, ...] = ()

    def __post_init__(self) -> None:
        names = (self.name, self.series_column, self.time_column, self.target_column)
        if any(not isinstance(value, str) or not value.strip() for value in names):
            raise ValueError("Forecasting name and column names must be nonempty.")
        if len(set(names[1:])) != 3:
            raise ValueError("Series, time and target columns must be distinct.")
        if self.dynamic_features is not None:
            if not isinstance(self.dynamic_features, type) or not issubclass(
                self.dynamic_features, BaseModel
            ):
                raise TypeError("Dynamic features must be a Pydantic model class.")
            fields = self.dynamic_features.model_fields
            if (
                not fields
                or any(not name.strip() for name in fields)
                or set(fields).intersection(names[1:])
            ):
                raise ValueError(
                    "Dynamic feature names must be distinct nonempty strings."
                )
            if any(
                field.annotation not in (int, float)
                or not field.is_required()
                or (field.alias is not None and field.alias != name)
                or field.validation_alias is not None
                and field.validation_alias != name
                or field.serialization_alias is not None
                and field.serialization_alias != name
                for name, field in fields.items()
            ):
                raise ValueError(
                    "Dynamic features must be required numeric fields without aliases."
                )
        if not isinstance(self.fourier, tuple) or any(
            not isinstance(spec, FourierSpec) for spec in self.fourier
        ):
            raise TypeError("Fourier specifications must be a tuple of FourierSpec.")
        harmonics = [
            Fraction(order, spec.season_length)
            for spec in self.fourier
            for order in range(1, spec.k + 1)
        ]
        if len(set(harmonics)) != len(harmonics):
            raise ValueError("Fourier specifications contain duplicate harmonics.")
        if set(self.fourier_feature_columns).intersection(
            (*names[1:], *self.dynamic_feature_columns)
        ):
            raise ValueError("Fourier feature names collide with input columns.")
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

    @property
    def dynamic_feature_columns(self) -> tuple[str, ...]:
        """Return dynamic feature names in schema order."""
        return (
            tuple(self.dynamic_features.model_fields)
            if self.dynamic_features is not None
            else ()
        )

    @property
    def fourier_feature_columns(self) -> tuple[str, ...]:
        """Return generated Fourier feature names in library order."""
        return tuple(
            f"{operation}{order}_{spec.season_length}"
            for spec in self.fourier
            for operation in ("sin", "cos")
            for order in range(1, spec.k + 1)
        )

    def validate_dynamic_features(
        self, frame: pd.DataFrame, *, allow_missing: bool = False
    ) -> pd.DataFrame:
        """Validate dynamic feature values, optionally preserving missing inputs.

        Args:
            frame: DataFrame containing exactly the dynamic feature columns.
            allow_missing: Preserve nulls for source preparation.

        Returns:
            Validated features, normalized unless missing inputs are allowed.

        Raises:
            ValueError: If the features violate their schema or numeric contract.
        """
        columns = self.dynamic_feature_columns
        if not frame.columns.is_unique or set(frame.columns) != set(columns):
            raise ValueError(f"Forecast features must contain exactly {list(columns)}.")
        if self.dynamic_features is None:
            return frame.copy()
        if not allow_missing and frame.isna().any().any():
            raise ValueError("Forecast features must contain no nulls.")
        for column in columns:
            try:
                values = pd.to_numeric(frame[column].dropna(), errors="raise")
                if not np.isfinite(values.to_numpy(dtype=float)).all():
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Forecast feature {column!r} must be finite numeric."
                ) from exc
        adapter: TypeAdapter[list[BaseModel]] = TypeAdapter(
            GenericAlias(list, self.dynamic_features)
        )
        chunks = []
        for start, chunk in normalized_chunks(frame.loc[:, columns]):
            records = chunk.to_dict("records")
            if allow_missing:
                validate_records(adapter, records, start, allow_missing=True)
            else:
                models = validate_records(adapter, records, start)
                chunks.append(
                    pd.DataFrame(
                        [model.model_dump(include=set(columns)) for model in models],
                        columns=columns,
                        index=chunk.index,
                    )
                )
        if allow_missing or frame.empty:
            return frame.copy()
        result = pd.concat(chunks)
        for column in columns:
            try:
                values = pd.to_numeric(result[column], errors="raise")
                if not np.isfinite(values.to_numpy(dtype=float)).all():
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Forecast feature {column!r} must be finite numeric."
                ) from exc
            result[column] = values
        return result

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
            *self.dynamic_feature_columns,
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
        if self.dynamic_features is not None:
            columns = list(self.dynamic_feature_columns)
            result[columns] = self.validate_dynamic_features(result[columns])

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
        columns = [self.series_column, self.time_column, *self.dynamic_feature_columns]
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
        feature_columns = list(self.dynamic_feature_columns)
        result[feature_columns] = self.validate_dynamic_features(
            result[feature_columns]
        )
        return result.sort_values(columns[:2]).reset_index(drop=True)
