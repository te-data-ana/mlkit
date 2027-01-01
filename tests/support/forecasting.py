"""Forecasting-specific synthetic cases and data helpers."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from mlkit.forecasting.preparation import UCIForecastingPreparation
from mlkit.use_cases import ForecastingUseCase


def forecast_history(
    *,
    periods: int = 100,
    frequency: str = "10min",
    series: tuple[str, ...] = ("a", "b", "c"),
) -> pd.DataFrame:
    """Build fresh, ordered history on a grid shared by all series."""
    times = pd.date_range("2020-01-01", periods=periods, freq=frequency)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "zone": zone,
                    "time": times,
                    "target": np.arange(periods, dtype=float) + i,
                }
            )
            for i, zone in enumerate(series)
        ],
        ignore_index=True,
    )


class ForecastOracleWeather(BaseModel):
    """Dynamic weather features for oracle tests."""

    temperature: float
    wind_speed: float


@pytest.fixture
def forecast_oracle_case(
    forecast_case: ForecastingUseCase,
) -> ForecastingUseCase:
    """Return the shared forecast case with dynamic weather features."""
    return replace(forecast_case, dynamic_features=ForecastOracleWeather)


@pytest.fixture
def forecast_oracle_history() -> pd.DataFrame:
    """Build short history with observed weather for oracle tests."""
    times = pd.date_range("2020-01-01", periods=9, freq="10min")
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "zone": zone,
                    "time": times,
                    "target": range(9),
                    "temperature": range(9),
                    "wind_speed": [1.0] * 9,
                }
            )
            for zone in ("a", "b", "c")
        ],
        ignore_index=True,
    )


class ForecastPreparationWeather(BaseModel):
    """Dynamic weather features for preparation tests."""

    temperature: float
    rain: float


def forecast_preparation_case() -> ForecastingUseCase:
    """Build a forecasting use case for UCI preparation tests."""
    return ForecastingUseCase(
        name="sample",
        description=None,
        series_column="station",
        time_column="time",
        target_column="count",
        frequency="h",
        horizon=2,
        dynamic_features=ForecastPreparationWeather,
        target_type="count",
    )


def forecast_preparation_spec() -> UCIForecastingPreparation:
    """Build a basic UCI forecasting preparation specification."""
    return UCIForecastingPreparation(
        use_case="sample",
        time_column="time",
        time_format="%Y-%m-%d %H:%M",
        target_series={"volume": "station_a"},
        dynamic_features={"temp": "temperature", "rain": "rain"},
        duplicates="aggregate",
        feature_aggregation={"temperature": "mean", "rain": "first"},
    )


def forecast_preparation_encoded_spec() -> UCIForecastingPreparation:
    """Build a preparation specification with encoded target features."""
    return UCIForecastingPreparation(
        use_case="sample",
        time_column="date",
        time_format="%d/%m/%Y",
        hour_column="hour",
        target_series={"volume": "station_a"},
        target_source="features",
        dynamic_features={"temp": "temperature"},
        target_feature_columns=("status",),
        categorical_features={
            "category": {"a": "category_a", "b": "category_b"},
            "status": {"yes": "active", "no": None},
        },
    )


class ForecastingTemperatureFeatures(BaseModel):
    """Weather feature schema for forecasting pipeline tests."""

    temperature: float


def forecast_preparation(
    *, time_format: str = "%Y-%m-%d %H:%M", dynamic: bool = False
) -> UCIForecastingPreparation:
    """Build a UCI preparation specification with optional dynamic features."""
    return UCIForecastingPreparation(
        use_case="sample",
        time_column="time",
        time_format=time_format,
        target_series={"first": "zone_1", "second": "zone_2"},
        dynamic_features={"temperature": "temperature"} if dynamic else {},
    )
