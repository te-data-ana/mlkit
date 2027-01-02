"""Test batch prediction with a registered model end to end."""

from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mlkit import data
from mlkit.serving import batch
from mlkit.tracking.registry import ModelRegistry
from mlkit.training import TrainingResult
from mlkit.use_cases import UseCase
from tests.integration import RegisteredModel

pytestmark = pytest.mark.usefixtures(
    "isolated_cli_environment", "synthetic_use_case_registry"
)


def test_batch_prediction_uses_registered_model(
    binary_use_case: UseCase,
    generated_inference_csv: Path,
    registered_model: RegisteredModel,
) -> None:
    result = registered_model.result
    assert isinstance(result, TrainingResult)
    assert isinstance(result.trained_pipeline, Pipeline)
    assert result.feature_names_in and result.feature_names_out
    for metric in ("roc_auc", "accuracy", "brier_score"):
        assert 0 <= result.metrics[metric] <= 1
    assert result.metrics["fit_time_sec"] >= 0

    input_df = data.load_raw_data(
        file_name=generated_inference_csv.name,
        index_col="customer_id",
        data_dir=generated_inference_csv.parent,
    )

    predictions = batch.run_batch_prediction(
        df=input_df,
        use_case=binary_use_case,
        tracking_uri=registered_model.tracking_uri,
        model_name=registered_model.model_name,
        model_alias=registered_model.model_alias,
    )

    assert len(predictions) == len(pd.read_csv(generated_inference_csv))
    assert predictions["predicted_probability_1"].between(0, 1).all()
    assert predictions["predicted_value"].isin([0, 1]).all()
    registry = ModelRegistry()
    model_version = registry.get_model_version_by_alias(
        model_name=registered_model.model_name,
        model_alias=registered_model.model_alias,
    )
    run = registry.client.get_run(model_version.run_id)
    threshold = float(run.data.params["class_threshold"])
    assert (predictions["threshold"] == threshold).all()
    assert predictions["model_version"].notna().all()
