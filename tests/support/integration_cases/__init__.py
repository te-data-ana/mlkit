"""Shared data and fixtures for tests split across testing levels."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from mlkit.data import splitting, storage
from mlkit.evaluation.feature_importance import FeatureImportance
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


@pytest.fixture
def valid_analysis_df() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "age": [31, 48],
            "tenure": [15, 19],
            "usage_frequency": [12, 22],
            "support_calls": [1, 2],
            "payment_delay": [1, 4],
            "last_interaction": [5, 9],
            "total_spend": [220.0, 470.0],
            "gender": ["Female", "Male"],
            "subscription_type": ["Basic", "Premium"],
            "contract_length": ["Monthly", "Annual"],
            "reference_date": pd.to_datetime(["2026-02-01", "2026-02-02"]),
            "predicted_probability_0": [0.65, 0.25],
            "predicted_probability_1": [0.35, 0.75],
            "predicted_value": [0, 1],
            "model_version": [1, 1],
        }
    )
    return df


@pytest.fixture
def valid_prediction_log_path(tmp_path: Path) -> Path:
    path = tmp_path / "predictions.jsonl"
    records = [
        {
            "event": "prediction",
            "request_id": "req-1",
            "reference_date": "2026-02-01T00:00:00Z",
            "latency_ms": 12.5,
            "model_name": "churn-model",
            "model_alias": "champion",
            "model_version": 1,
            "predicted_value": 0,
            "predicted_probabilities": {"0": 0.65, "1": 0.35},
            "class_threshold": 0.5,
            "features": {
                "age": 31,
                "tenure": 15,
                "usage_frequency": 12,
                "support_calls": 1,
                "payment_delay": 1,
                "last_interaction": 5,
                "total_spend": 220.0,
                "gender": "Female",
                "subscription_type": "Basic",
                "contract_length": "Monthly",
            },
        },
        {
            "event": "prediction",
            "request_id": "req-2",
            "reference_date": "2026-02-02T00:00:00Z",
            "latency_ms": 18.0,
            "model_name": "churn-model",
            "model_alias": "champion",
            "model_version": 1,
            "predicted_value": 1,
            "predicted_probabilities": {"0": 0.25, "1": 0.75},
            "class_threshold": 0.5,
            "features": {
                "age": 48,
                "tenure": 19,
                "usage_frequency": 22,
                "support_calls": 2,
                "payment_delay": 4,
                "last_interaction": 9,
                "total_spend": 470.0,
                "gender": "Male",
                "subscription_type": "Premium",
                "contract_length": "Annual",
            },
        },
    ]
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return path


@pytest.fixture
def valid_error_log_path(tmp_path: Path) -> Path:
    path = tmp_path / "prediction_errors.jsonl"
    records = [
        {
            "event": "prediction_error",
            "request_id": "err-1",
            "reference_date": "2026-02-03T00:00:00Z",
            "latency_ms": 55.0,
            "model_name": "churn-model",
            "model_alias": "champion",
            "model_version": 1,
            "error_type": "ValueError",
            "error_message": "bad input",
            "traceback": "Traceback ...",
            "features": {
                "age": 40,
                "tenure": 10,
                "usage_frequency": 5,
                "support_calls": 2,
                "payment_delay": 0,
                "last_interaction": 3,
                "total_spend": 300.0,
                "gender": "Female",
                "subscription_type": "Standard",
                "contract_length": "Quarterly",
            },
        }
    ]
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return path


def forecast_preparation(
    *, time_format: str = "%Y-%m-%d %H:%M", dynamic: bool = False
) -> UCIForecastingPreparation:
    return UCIForecastingPreparation(
        use_case="sample",
        time_column="time",
        time_format=time_format,
        target_series={"first": "zone_1", "second": "zone_2"},
        dynamic_features={"temperature": "temperature"} if dynamic else {},
    )


def write_snapshot(
    directory: Path, features: pd.DataFrame, targets: pd.DataFrame
) -> None:
    features.to_parquet(directory / "features.parquet")
    targets.to_parquet(directory / "targets.parquet")


class SignalFeatures(BaseModel):
    signal: float


SIGNAL_USE_CASE = UseCase(
    name="signal",
    description="Signal use case",
    task="classification",
    target_column="target",
    time_column="reference_date",
    feature_schema=SignalFeatures,
    feature_builder_factory=IdentityFeatureBuilder,
)
