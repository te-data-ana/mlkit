"""Test serving batch prediction behavior."""

import logging
from dataclasses import replace
from unittest.mock import Mock

import pandas as pd
import pytest

from mlkit.serving import batch
from mlkit.tracking.manifest import TrainingManifest
from mlkit.use_cases import ClassTargetValues, UseCase

pytestmark = pytest.mark.usefixtures(
    "isolated_cli_environment", "synthetic_use_case_registry"
)


@pytest.mark.parametrize("target_classes", [(0, 1), (0, 1, 2)])
def test_run_batch_prediction_validates_and_returns_prediction_dataframe(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    target_classes: tuple[int, ...],
) -> None:
    use_case = replace(binary_use_case, target_values=ClassTargetValues(target_classes))
    input_df = pd.DataFrame({"age": [45]})
    validated_df = pd.DataFrame({"age": [45]})
    probability = 1 / len(target_classes)
    prediction_df = pd.DataFrame(
        {f"predicted_probability_{label}": [probability] for label in target_classes}
    )

    validate_data = Mock(return_value=validated_df)
    load_model = Mock(return_value=Mock())
    predictor = Mock()
    predictor.predict_batch.return_value = prediction_df
    monkeypatch.setattr(batch, "validate_data", validate_data)
    monkeypatch.setattr(batch, "load_model", load_model)
    monkeypatch.setattr(batch, "Predictor", Mock(return_value=predictor))

    with caplog.at_level(logging.INFO, logger=batch.logger.name):
        result = batch.run_batch_prediction(df=input_df, use_case=use_case)

    validate_data.assert_called_once_with(df=input_df, use_case=use_case)
    load_model.assert_called_once_with(
        use_case=use_case,
        tracking_uri=None,
        model_name=None,
        model_alias=None,
        model_version=None,
        manifest=None,
        settings=None,
    )
    predictor.predict_batch.assert_called_once_with(
        df=validated_df, add_prediction_timestamp=False
    )
    pd.testing.assert_frame_equal(result, prediction_df)
    for label in target_classes:
        assert (
            f"Average predicted probability for class {label}: {probability:.4f}"
            in caplog.text
        )


def test_run_batch_prediction_uses_exact_model_version(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    load_model = Mock(return_value=Mock())
    predictor = Mock()
    predictor.predict_batch.return_value = pd.DataFrame(
        {"predicted_probability_0": [0.3], "predicted_probability_1": [0.7]}
    )

    monkeypatch.setattr(batch, "validate_data", lambda df, use_case: df)
    monkeypatch.setattr(batch, "load_model", load_model)
    monkeypatch.setattr(batch, "Predictor", Mock(return_value=predictor))

    batch.run_batch_prediction(
        df=pd.DataFrame({"age": [30]}),
        use_case=binary_use_case,
        model_name="churn-risk",
        model_version=8,
    )

    load_model.assert_called_once_with(
        use_case=binary_use_case,
        tracking_uri=None,
        model_name="churn-risk",
        model_alias=None,
        model_version=8,
        manifest=None,
        settings=None,
    )


def test_run_batch_prediction_uses_manifest(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    training_manifest_factory: TrainingManifest,
) -> None:
    manifest = training_manifest_factory()
    manifest = replace(
        manifest,
        model=replace(manifest.model, model_version=None),
    )
    load_model = Mock(return_value=Mock())
    predictor = Mock()
    predictor.predict_batch.return_value = pd.DataFrame(
        {"predicted_probability_0": [0.3], "predicted_probability_1": [0.7]}
    )
    monkeypatch.setattr(batch, "validate_data", lambda df, use_case: df)
    monkeypatch.setattr(batch, "load_model", load_model)
    monkeypatch.setattr(batch, "Predictor", Mock(return_value=predictor))

    batch.run_batch_prediction(
        df=pd.DataFrame({"age": [30]}),
        use_case=binary_use_case,
        manifest=manifest,
    )

    load_model.assert_called_once_with(
        use_case=binary_use_case,
        tracking_uri=None,
        model_name=None,
        model_alias=None,
        model_version=None,
        manifest=manifest,
        settings=None,
    )


def test_batch_prediction_logs_and_reraises_on_failure(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        batch,
        "validate_data",
        Mock(side_effect=RuntimeError("boom")),
    )
    log_exception = Mock()
    monkeypatch.setattr(batch.logger, "exception", log_exception)

    with pytest.raises(RuntimeError, match="boom"):
        batch.run_batch_prediction(
            df=pd.DataFrame({"age": [45]}),
            use_case=binary_use_case,
        )

    log_exception.assert_called_once()
