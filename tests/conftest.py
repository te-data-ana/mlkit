"""Fixtures shared by configuration, model, and training tests."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from mlkit.config.schemas import (
    CalibrationConfig,
    ClassifierConfig,
    PreprocessingConfig,
    PromotionConfig,
    TrainingConfig,
)
from mlkit.evaluation import metrics
from mlkit.tracking.manifest import (
    LoggedModelReference,
    ManifestData,
    ManifestEvaluation,
    ManifestLifecycle,
    ManifestModel,
    ManifestRun,
    ManifestTraining,
    TrainingManifest,
)
from mlkit.use_cases import UseCase, registry
from tests.sample_cases import SampleFeatureBuilder, SampleFeatures


@pytest.fixture
def binary_use_case() -> UseCase:
    return UseCase(
        name="binary_uc",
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
    return replace(random_use_case, name="multi_uc", target_classes=(0, 1, 2))


@pytest.fixture
def multiclass_data_factory(
    generated_training_df: pd.DataFrame,
) -> Callable[[int], pd.DataFrame]:
    def make_frame(rows: int) -> pd.DataFrame:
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
        frame["label"] = np.arange(rows) % 3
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
) -> Callable[..., TrainingManifest]:
    def _create(promotion_decision: dict | None = None) -> TrainingManifest:

        evaluation = metrics.evaluate_model(
            y_true=np.array([0, 0, 1, 1]),
            y_prob=np.array([0.1, 0.4, 0.6, 0.9]),
            threshold=0.5,
            fit_time_sec=1.2,
            pred_time_sec=0.3,
        )

        return TrainingManifest(
            run=ManifestRun(
                run_id="run-123",
                run_name="rf__oot_26q1",
                run_start="2026-12-01T00:00:00",
                run_end="2026-12-01T01:00:00",
            ),
            model=ManifestModel(
                use_case=binary_use_case.name,
                model_name="churn-risk",
                model_version=4,
                model_reference=LoggedModelReference(
                    model_uri="runs:/run-123/model",
                    model_uuid="model-123",
                    artifact_path="model",
                    mlflow_version="3.16.0",
                ),
                description="Binary classification use case",
            ),
            data=ManifestData(
                target_column="label",
                time_column="reference_date",
                split_name="oot_26q1",
                split_metadata={
                    "split_strategy": "temporal",
                    "split_fit_rows": 80,
                    "split_validation_rows": 20,
                    "split_test_rows": 25,
                    "split_fit_start": "2025-01-01T00:00:00",
                    "split_fit_end": "2025-12-31T00:00:00",
                    "split_test_start": "2026-01-01T00:00:00",
                    "split_test_end": "2026-03-31T00:00:00",
                },
            ),
            training=ManifestTraining(
                classifier_name="clf_name",
                classifier_alias="clf_alias",
                target_classes=(0, 1),
                feature_count=2,
                feature_names_in=["feature_in_1", "feature_in_2"],
                feature_names_out=["feature_out_1", "feature_out_2"],
                tuning_enabled=False,
                n_jobs=1,
                calibration="none",
                class_selection_strategy="max_f1",
                threshold_data="validation split",
                threshold=0.5,
            ),
            evaluation=ManifestEvaluation(metrics=vars(evaluation)),
            lifecycle=ManifestLifecycle(
                registration_enabled=True,
                promotion_enabled=bool(promotion_decision),
                promotion_decision=promotion_decision or {},
            ),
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
            model=ClassifierConfig(
                classifier="lr",
                classifier_params={},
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
def sample_training_data(
    sample_features_df: pd.DataFrame,
    sample_training_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    X = sample_features_df.copy()
    y = sample_training_df.loc[X.index, "label"].copy()

    return X, y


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


@pytest.fixture
def mlflow_test_setup(tmp_path: Path) -> dict[str, Any]:
    """Return a dictionary of MLflow test parameters for use in training and inference tests."""
    return {
        "tmp_path": tmp_path,
        "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
    }


@pytest.fixture
def sample_config_yaml(mlflow_test_setup: dict[str, Any]) -> Path:
    """Write a sample training configuration to a temporary YAML file."""

    tmp_path = mlflow_test_setup["tmp_path"]
    config_path = tmp_path / "training.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "use_case": "binary_uc",
                "split": {"name": "integration"},
                "random_state": 26,
                "seeds": {"classifier": 42},
                "model": {
                    "classifier": "lr",
                    "classifier_params": {},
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
        )
    )
    return config_path


@pytest.fixture
def registered_model(
    monkeypatch: pytest.MonkeyPatch,
    generated_training_df: pd.DataFrame,
    mlflow_test_setup: dict[str, Any],
    sample_config_yaml: Path,
    binary_use_case: UseCase,
    synthetic_use_case_registry: None,
) -> dict[str, object]:
    """Train and register a model in an isolated temporary MLflow store."""
    from mlkit import train
    from mlkit.data import splitting, storage

    use_case = binary_use_case.name
    tmp_path = mlflow_test_setup["tmp_path"]
    tracking_uri = mlflow_test_setup["tracking_uri"]
    artifact_dir = tmp_path / "artifacts"

    settings = SimpleNamespace(
        config_dir=tmp_path,
        data_dir=tmp_path,
        artifact_dir=tmp_path / "artifacts",
        mlflow_tracking_uri=tracking_uri,
    )
    monkeypatch.setattr(storage, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(splitting, "RuntimeSettings", lambda: settings)
    monkeypatch.setattr(train, "RuntimeSettings", lambda: settings)

    split_name = "integration"

    df = pd.concat([generated_training_df] * 10, ignore_index=True)
    df.columns = splitting.normalize_strings(df.columns)
    df["reference_date"] = pd.date_range("2026-01-01", periods=len(df))

    storage.write_parquet_dataset(
        df=df,
        dataset_name="integration",
        timestamp_column="reference_date",
    )

    _ = splitting.create_data_splits(
        use_case=binary_use_case,
        df=df,
        split_name=split_name,
    )

    result = train.run_training_job(
        config_file=sample_config_yaml,
        tracking_uri=tracking_uri,
        artifact_dir=artifact_dir,
        register_model=True,
        promote_model=True,
    )

    return {
        "result": result,
        "tracking_uri": tracking_uri,
        "artifact_dir": artifact_dir,
        "model_name": f"{use_case}-model",
        "model_alias": "champion",
    }
