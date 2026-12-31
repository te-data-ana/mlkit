"""Shared data and fixtures for tests split across testing levels."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from mlkit.data import splitting, storage
from mlkit.evaluation import FeatureImportance
from mlkit.forecasting.preparation import UCIForecastingPreparation
from mlkit.models import IdentityFeatureBuilder
from mlkit.use_cases import ForecastingUseCase, UseCase


class ForecastOracleWeather(BaseModel):
    temperature: float
    wind_speed: float


@pytest.fixture
def forecast_oracle_oracle_case(
    forecast_case: ForecastingUseCase,
) -> ForecastingUseCase:
    return replace(forecast_case, dynamic_features=ForecastOracleWeather)


@pytest.fixture
def forecast_oracle_oracle_history() -> pd.DataFrame:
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
    temperature: float
    rain: float


def forecast_preparation_case() -> ForecastingUseCase:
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


SPLITTING_NAMES = ("fit", "validation", "test", "monitoring")


@pytest.fixture
def splitting_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    settings = SimpleNamespace(data_dir=tmp_path)
    monkeypatch.setattr(storage, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(splitting, "RuntimeSettings", lambda: settings)
    return tmp_path


def splitting_parts(splitting_data_dir: Path, name: str = "s") -> list[pd.DataFrame]:
    return [
        pd.read_parquet(splitting_data_dir / "splits" / f"{name}_{part}.parquet")
        for part in SPLITTING_NAMES
    ]


def features_importance(
    names: Sequence[str], means: Sequence[float]
) -> FeatureImportance:
    return FeatureImportance(
        fold=None,
        importances=pd.DataFrame({"feature": names, "mean": means, "std": 0.0}),
        scorer="roc_auc",
    )


class ForecastingTemperatureFeatures(BaseModel):
    temperature: float


class UseCaseReuseAlternateInput(BaseModel):
    amount: float
    category: str


USE_CASE_REUSE_ALTERNATE_USE_CASE = UseCase(
    name="alternate",
    description="Alternate use case",
    task="classification",
    target_column="label",
    time_column="event_date",
    feature_schema=UseCaseReuseAlternateInput,
    feature_builder_factory=IdentityFeatureBuilder,
    index_column="record_id",
    metadata_fields={"record_id": int},
)


def use_case_reuse_alternate_df(rows: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amount": np.arange(rows, dtype=float),
            "category": ["even" if row % 2 == 0 else "odd" for row in range(rows)],
            "record_id": range(rows),
            "label": [row % 2 for row in range(rows)],
            "event_date": pd.date_range("2026-01-01", periods=rows),
        }
    )
