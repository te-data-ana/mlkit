"""Fixtures shared by configuration, model, and training tests."""

import os
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mlkit.config.forecasting import ForecastFeatures
from mlkit.config.schemas import (
    CalibrationConfig,
    ModelConfig,
    PreprocessingConfig,
    PromotionConfig,
    TrainingConfig,
)
from mlkit.tracking.manifest import (
    LoggedModelReference,
    ManifestModel,
    ManifestRun,
    ManifestTraining,
    TrainingManifest,
)
from mlkit.use_cases import (
    ClassTargetValues,
    ContinuousTargetValues,
    ForecastingUseCase,
    UseCase,
    registry,
)
from tests.integration import local_mlflow_uri, registered_model
from tests.support.data import regression_frame
from tests.support.fixtures import (
    mock_model_factory,
    mock_training_result,
    sample_config_yaml,
    sample_features_df,
    sample_input,
)
from tests.support.forecasting import (
    forecast_history,
)
from tests.support.forecasting import (
    forecast_oracle_case as oracle_case,
)
from tests.support.forecasting import (
    forecast_oracle_history as oracle_history,
)
from tests.support.monitoring import (
    valid_analysis_df,
    valid_error_log_path,
    valid_prediction_log_path,
    valid_reference_df,
)
from tests.support.schemas import (
    RegressionFeatures,
    SampleFeatureBuilder,
    SampleFeatures,
)
from tests.support.splitting import splitting_data_dir as data_dir

__all__ = [
    "data_dir",
    "local_mlflow_uri",
    "mock_model_factory",
    "mock_training_result",
    "oracle_case",
    "oracle_history",
    "registered_model",
    "sample_config_yaml",
    "sample_features_df",
    "sample_input",
    "valid_analysis_df",
    "valid_error_log_path",
    "valid_prediction_log_path",
    "valid_reference_df",
]


@pytest.fixture
def isolated_cli_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Exercise CLI dispatch without replacing pytest's root log handlers."""
    from mlkit import cli

    monkeypatch.setattr(cli, "configure_logging", lambda: None)
    with patch.dict(os.environ):
        yield


@pytest.fixture
def serving_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep serving settings and prediction logs local to the test."""
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("LOGGING_DIR", str(tmp_path))
    monkeypatch.setenv("LOG_FEATURES", "true")
    monkeypatch.setenv("REQUEST_ID_HEADER", "X-Request-ID")
    monkeypatch.setenv("API_PORT", "8000")
    for name in ("MODEL_MANIFEST", "MODEL_NAME", "MODEL_ALIAS", "MODEL_VERSION"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def forecast_case() -> ForecastingUseCase:
    return ForecastingUseCase(
        name="sample",
        description=None,
        series_column="zone",
        time_column="time",
        target_column="target",
        frequency="10min",
        horizon=6,
    )


@pytest.fixture
def forecast_features() -> ForecastFeatures:
    return ForecastFeatures(lags=[1, 6, 12], date_features=["hour"])


@pytest.fixture
def history_df() -> pd.DataFrame:
    return forecast_history()


@pytest.fixture
def binary_use_case() -> UseCase:
    return UseCase(
        name="binary_uc",
        description="Fixture use case",
        task="classification",
        target_column="label",
        time_column="reference_date",
        feature_schema=SampleFeatures,
        feature_builder_factory=SampleFeatureBuilder,
        index_column="customer_id",
        metadata_fields={"customer_id": int},
    )


@pytest.fixture
def random_use_case(binary_use_case: UseCase) -> UseCase:
    return replace(
        binary_use_case,
        name="random_uc",
        target_column="label",
        time_column=None,
        split_strategy="stratified_random",
        index_column=None,
        metadata_fields={},
    )


@pytest.fixture
def multiclass_use_case(random_use_case: UseCase) -> UseCase:
    return replace(
        random_use_case, name="multi_uc", target_values=ClassTargetValues((0, 1, 2))
    )


@pytest.fixture
def multiclass_use_case_factory(random_use_case: UseCase) -> Callable[[int], UseCase]:
    def make_use_case(classes: int) -> UseCase:
        return replace(
            random_use_case,
            name=f"multi_{classes}_uc",
            target_values=ClassTargetValues(tuple(range(classes))),
        )

    return make_use_case


@pytest.fixture
def regression_use_case() -> UseCase:
    return UseCase(
        name="regression_uc",
        description="Synthetic regression use case",
        task="regression",
        target_column="target",
        feature_schema=RegressionFeatures,
        split_strategy="random",
        target_values=ContinuousTargetValues(),
    )


@pytest.fixture
def regression_data_factory() -> Callable[[int], pd.DataFrame]:
    return regression_frame


@pytest.fixture
def multiclass_data_factory(
    generated_training_df: pd.DataFrame,
) -> Callable[..., pd.DataFrame]:
    def make_frame(rows: int, classes: int = 3) -> pd.DataFrame:
        frame = (
            pd.concat(
                [generated_training_df]
                * (
                    (rows + len(generated_training_df) - 1)
                    // len(generated_training_df)
                ),
                ignore_index=True,
            )
            .iloc[:rows]
            .copy()
        )
        frame.columns = [column.lower().replace(" ", "_") for column in frame.columns]
        frame = frame.drop(columns="label")
        frame["label"] = np.arange(rows) % classes
        return frame

    return make_frame


@pytest.fixture
def synthetic_use_case_registry(
    monkeypatch: pytest.MonkeyPatch,
    binary_use_case: UseCase,
    random_use_case: UseCase,
    multiclass_use_case: UseCase,
) -> None:
    def entry_points(*, group: str) -> list[SimpleNamespace]:
        assert group == registry.ENTRY_POINT_GROUP
        return [
            SimpleNamespace(load=lambda case=case: case)
            for case in (binary_use_case, random_use_case, multiclass_use_case)
        ]

    monkeypatch.setattr(registry, "USE_CASES", {})
    monkeypatch.setattr(registry, "_DISCOVERED", False)
    monkeypatch.setattr(registry, "entry_points", entry_points)


@pytest.fixture
def training_manifest_factory(
    binary_use_case: UseCase,
) -> Callable[[], TrainingManifest]:
    def _create() -> TrainingManifest:
        return TrainingManifest(
            run=ManifestRun(run_id="run-123"),
            model=ManifestModel(
                use_case=binary_use_case.name,
                model_name="churn-risk",
                model_version=4,
                model_reference=LoggedModelReference(
                    model_uri="runs:/run-123/model",
                    model_uuid="model-123",
                ),
            ),
            training=ManifestTraining.from_use_case(binary_use_case, threshold=0.5),
        )

    return _create


@pytest.fixture
def config_factory() -> Callable[..., TrainingConfig]:
    def _create(**overrides) -> TrainingConfig:

        config = TrainingConfig(
            use_case="binary_uc",
            split_name="temporal",
            preprocessing=PreprocessingConfig(
                numeric_impute_strategy="mean",
                categorical_impute_strategy="most_frequent",
            ),
            model=ModelConfig(
                model_alias="lr",
                model_params={},
            ),
            calibration=CalibrationConfig(),
            promotion=PromotionConfig(),
        )

        for key, value in overrides.items():
            setattr(config.model, key, value)

        return config

    return _create


@pytest.fixture
def sample_training_df() -> pd.DataFrame:
    # Includes the churn target for training and end-to-end pipeline tests.
    df = pd.DataFrame(
        {
            "age": [35, 42, 28, 55, 61, 39, 47, 33, 50, 44],
            "tenure": [0, 12, 24, 60, None, 50, 42, 14, 6, None],
            "contract_length": [
                "Monthly",
                "Quarterly",
                "Annual",
                "Monthly",
                "Monthly",
                "Quarterly",
                "Annual",
                "Monthly",
                "Monthly",
                None,
            ],
            "usage_frequency": [10, 20, 30, None, 15, 5, 25, 10, None, 5],
            "last_interaction": [5, 15, 20, 10, None, 25, 5, 2, 1, None],
            "total_spend": [0, 400, 1000, None, 750, 150, 450, 800, None, 250],
            "support_calls": [10, 6, 1, 2, None, 9, 7, 3, 4, 5],
            "payment_delay": [25, 10, 0, None, 30, 22, 12, 2, 0, None],
            "gender": [
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
            ],
            "subscription_type": [
                "Basic",
                "Standard",
                "Premium",
                "Basic",
                "Standard",
                "Premium",
                "Basic",
                "Standard",
                "Premium",
                "Basic",
            ],
            "label": [1, 0, 0, 1, 0, 1, 0, 0, 1, 1],
        }
    )
    df["contract_length"] = df["contract_length"].astype("str")
    return df


@pytest.fixture
def temporal_sample_training_df(sample_training_df: pd.DataFrame) -> pd.DataFrame:
    """Return sample training data with a chronological reference date."""
    df = sample_training_df.copy()
    df["reference_date"] = pd.date_range("2026-01-01", periods=len(df))
    return df


@pytest.fixture
def generated_training_df() -> pd.DataFrame:
    """Return deterministic schema-valid training data for integration tests."""
    return pd.DataFrame(
        {
            "Age": [22, 31, 44, 57, 29, 63, 38, 48, 71, 26, 52, 35],
            "Tenure": [2, 8, 14, 30, 4, 42, 18, 25, 55, 6, 36, 11],
            "Usage Frequency": [3, 8, 12, 22, 5, 28, 14, 18, 30, 4, 20, 9],
            "Support Calls": [8, 5, 3, 1, 7, 0, 4, 2, 0, 9, 1, 6],
            "Payment Delay": [20, 12, 5, 0, 18, 0, 7, 2, 0, 25, 1, 15],
            "Last Interaction": [35, 20, 12, 3, 28, 1, 10, 6, 2, 40, 4, 18],
            "total_spend": [
                100.0,
                450.0,
                900.0,
                240.0,
                250.0,
                400.0,
                900.0,
                800.0,
                650.0,
                150.0,
                300.0,
                700.0,
            ],
            "Gender": [
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
            ],
            "Subscription Type": [
                "Basic",
                "Standard",
                "Premium",
                "Premium",
                "Basic",
                "Premium",
                "Standard",
                "Premium",
                "Premium",
                "Basic",
                "Standard",
                "Standard",
            ],
            "Contract Length": [
                "Monthly",
                "Quarterly",
                "Annual",
                "Annual",
                "Monthly",
                "Annual",
                "Quarterly",
                "Annual",
                "Annual",
                "Monthly",
                "Quarterly",
                "Monthly",
            ],
            "label": [1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1],
        },
        index=pd.Index(range(1001, 1013), name="customer_id"),
    )


@pytest.fixture
def generated_training_csv(tmp_path: Path, generated_training_df: pd.DataFrame) -> Path:
    """Write generated training data to a temporary CSV file."""
    path = tmp_path / "training.csv"
    generated_training_df.rename_axis("CustomerID").to_csv(path)
    return path


@pytest.fixture
def generated_inference_csv(
    tmp_path: Path, generated_training_df: pd.DataFrame
) -> Path:
    """Write generated inference data to a temporary CSV file."""
    path = tmp_path / "inference.csv"
    generated_training_df.drop(columns=["label"]).rename_axis("CustomerID").to_csv(path)
    return path
