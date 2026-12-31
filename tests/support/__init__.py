"""Reusable in-memory data builders and lightweight fixtures."""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import BaseModel

from mlkit.use_cases import UseCase

if TYPE_CHECKING:
    from mlkit.serving.model_loader import LoadedModel
    from mlkit.training import TrainingResult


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


def regression_frame(rows: int) -> pd.DataFrame:
    """Build fresh synthetic numeric features and a continuous target."""
    return pd.DataFrame(
        {
            "amount": np.arange(rows, dtype=float),
            "cycle": 1.0 + np.arange(rows) % 30,
            "target": np.arange(rows, dtype=float) / 3 + 0.25,
        }
    )


@pytest.fixture
def sample_config_yaml(tmp_path: Path) -> Path:
    """Write a sample training configuration to a temporary YAML file."""
    config_path = tmp_path / "training.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "use_case": "binary_uc",
                "split": {"name": "integration"},
                "random_state": 26,
                "seeds": {"model": 42},
                "model": {
                    "model_alias": "lr",
                    "model_params": {},
                },
                "preprocessing": {
                    "numeric_impute_strategy": "median",
                    "categorical_impute_strategy": "most_frequent",
                },
                "calibration": {
                    "n_splits": 3,
                    "n_bins": 10,
                },
                "promotion": {
                    "min_delta": 0.005,
                    "metric_weights": {
                        "roc_auc": 0.2,
                        "pr_auc": 0.2,
                        "f1": 0.2,
                        "brier_score": 0.2,
                        "calibration_error": 0.2,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return config_path


@pytest.fixture
def sample_input(binary_use_case: UseCase) -> BaseModel:
    """Return one valid input for the shared serving contract."""
    return binary_use_case.feature_schema(
        age=45,
        tenure=24,
        usage_frequency=12,
        support_calls=1,
        payment_delay=0,
        last_interaction=5,
        total_spend=800.0,
        gender="Female",
        subscription_type="Premium",
        contract_length="Annual",
    )


@pytest.fixture
def mock_model_factory(binary_use_case: UseCase) -> Callable[..., "LoadedModel"]:
    """Build fresh loaded-model substitutes for predictor and API tests."""
    from mlkit.serving.model_loader import LoadedModel, ModelMetadata

    def factory(proba: float = 0.5, threshold: float = 0.5) -> LoadedModel:
        class MockModel:
            classes_ = np.array([0, 1])

            def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
                return np.array([[1 - proba, proba]])

        metadata = ModelMetadata(
            model_name="churn-risk",
            model_alias="champion",
            model_version=5,
            model_threshold=threshold,
        )

        return LoadedModel(
            model=MockModel(),
            metadata=metadata,
            use_case=binary_use_case,
        )

    return factory


@pytest.fixture
def sample_features_df(sample_training_df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature subset with missing values for preprocessing tests."""
    df = sample_training_df.iloc[:5][
        [
            "tenure",
            "contract_length",
            "usage_frequency",
            "last_interaction",
            "total_spend",
            "support_calls",
            "payment_delay",
        ]
    ].copy()
    df.loc[df.index[-1], "contract_length"] = None
    df.loc[df.index[-1], "usage_frequency"] = 5
    df["contract_length"] = df["contract_length"].astype("str")
    return df


@pytest.fixture
def mock_training_result() -> "TrainingResult":
    """Return a lightweight training result without fitting or logging a model."""
    from matplotlib.figure import Figure
    from sklearn.pipeline import Pipeline

    from mlkit.models.features import IdentityFeatureBuilder
    from mlkit.training import TrainingResult

    return TrainingResult(
        trained_pipeline=Pipeline(steps=[("features", IdentityFeatureBuilder())]),
        metrics={},
        model_config={},
        feature_names_in=["a", "b"],
        feature_names_out=["a", "b", "c"],
        threshold=0.4,
        threshold_data="validation split",
        calibration_figure=Figure(),
    )


@pytest.fixture
def valid_reference_df() -> pd.DataFrame:
    """Return a fresh scored reference cohort for monitoring checks."""
    return pd.DataFrame(
        {
            "age": [30, 45, 52],
            "tenure": [12, 24, 8],
            "usage_frequency": [10, 20, 15],
            "support_calls": [2, 1, 3],
            "payment_delay": [0, 5, 2],
            "last_interaction": [4, 10, 7],
            "total_spend": [200.0, 500.0, 350.0],
            "gender": ["Female", "Male", "Female"],
            "subscription_type": ["Basic", "Premium", "Standard"],
            "contract_length": ["Monthly", "Annual", "Quarterly"],
            "label": [0, 1, 1],
            "reference_date": pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-01-03"]
            ),
            "predicted_probability_0": [0.8, 0.3, 0.2],
            "predicted_probability_1": [0.2, 0.7, 0.8],
            "predicted_value": [0, 1, 1],
            "model_version": [1, 1, 1],
        }
    )
