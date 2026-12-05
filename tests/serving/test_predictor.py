from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from mlkit.serving.model_loader import LoadedModel, ModelMetadata
from mlkit.serving.predictor import PredictionResult, Predictor
from mlkit.use_cases import UseCase


@pytest.mark.unit
def test_multiclass_prediction_uses_model_class_order(
    multiclass_use_case: UseCase, sample_input: BaseModel
) -> None:
    class Model:
        classes_ = np.array([2, 0, 1])

        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            return np.tile([0.6, 0.1, 0.3], (len(features), 1))

    predictor = Predictor(
        LoadedModel(
            Model(),
            ModelMetadata("sample", None, 1, None),
            multiclass_use_case,
        )
    )
    single = predictor.predict(sample_input)
    assert single.predicted_class == 2
    assert single.predicted_probabilities == {"0": 0.1, "1": 0.3, "2": 0.6}
    batch = predictor.predict_batch(pd.DataFrame([sample_input.model_dump()]))
    assert batch["predicted_class"].tolist() == [2]
    assert batch["predicted_probability_0"].tolist() == [0.1]


@pytest.mark.unit
def test_predict_returns_probability_class_and_metadata(
    mock_model_factory: Callable[..., LoadedModel], sample_input: BaseModel
) -> None:
    loaded_model = mock_model_factory(proba=0.8, threshold=0.5)

    result = Predictor(loaded_model).predict(sample_input)

    assert isinstance(result, PredictionResult)
    assert result.predicted_class == 1
    assert result.predicted_probabilities == pytest.approx({"0": 0.2, "1": 0.8})
    assert result.metadata == loaded_model.metadata
    assert result.metadata.model_name == "churn-risk"
    assert result.metadata.model_alias == "champion"
    assert result.metadata.model_threshold == 0.5


@pytest.mark.unit
@pytest.mark.parametrize(
    ("probability", "threshold", "expected_class"),
    [
        (0.4, 0.5, 0),
        (0.5, 0.5, 1),
        (0.7, 0.5, 1),
    ],
)
def test_predict_classifies_depending_on_threshold(
    probability: float,
    threshold: float,
    expected_class: int,
    mock_model_factory: Callable[..., LoadedModel],
    sample_input: BaseModel,
) -> None:
    loaded_model = mock_model_factory(proba=probability, threshold=threshold)

    result = Predictor(loaded_model).predict(sample_input)

    assert result.predicted_class == expected_class


@pytest.mark.unit
def test_binary_predictions_align_classes_and_preserve_threshold(
    binary_use_case: UseCase, sample_input: BaseModel
) -> None:
    class Model:
        classes_ = np.array([1, 0])

        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            return np.tile([0.6, 0.4], (len(features), 1))

    predictor = Predictor(
        LoadedModel(Model(), ModelMetadata("sample", None, 1, 0.7), binary_use_case)
    )
    single = predictor.predict(sample_input)
    batch = predictor.predict_batch(pd.DataFrame([sample_input.model_dump()]))
    assert single.predicted_probabilities == {"0": 0.4, "1": 0.6}
    assert single.predicted_class == 0
    assert batch["predicted_probability_0"].tolist() == [0.4]
    assert batch["predicted_probability_1"].tolist() == [0.6]
    assert batch["predicted_class"].tolist() == [0]


@pytest.mark.unit
def test_one_dimensional_binary_probabilities_are_rejected(
    binary_use_case: UseCase, sample_input: BaseModel
) -> None:
    class Model:
        classes_ = np.array([1, 0])

        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            return np.full(len(features), 0.6)

    predictor = Predictor(
        LoadedModel(Model(), ModelMetadata("sample", None, 1, 0.7), binary_use_case)
    )
    with pytest.raises(ValueError, match="probability columns"):
        predictor.predict(sample_input)


@pytest.mark.unit
def test_predict_batch_returns_predictions_and_preserves_index(
    mock_model_factory: Callable[..., LoadedModel],
) -> None:
    # Use two rows and a non-default index to verify batch mapping and index retention.
    loaded_model = mock_model_factory(proba=0.5, threshold=0.5)
    loaded_model.model.predict_proba = Mock(
        return_value=np.array([[0.8, 0.2], [0.3, 0.7]])
    )
    predictor = Predictor(loaded_model)
    input_df = pd.DataFrame({"feature": [10, 20]}, index=[101, 205])

    result = predictor.predict_batch(input_df)

    assert list(result.index) == [101, 205]
    assert list(result["predicted_probability_0"]) == [0.8, 0.3]
    assert list(result["predicted_probability_1"]) == [0.2, 0.7]
    assert list(result["predicted_class"]) == [0, 1]
    assert list(result["threshold"]) == [0.5, 0.5]
    assert list(result["model_version"]) == [5, 5]
    assert loaded_model.use_case.event_time_column not in result


@pytest.mark.unit
@pytest.mark.parametrize("time_column", [None, "event_date"])
def test_predict_batch_opt_in_adds_one_utc_timestamp_without_mutating_input(
    mock_model_factory: Callable[..., LoadedModel],
    monkeypatch: pytest.MonkeyPatch,
    time_column: str | None,
) -> None:
    loaded_model = mock_model_factory()
    loaded_model.use_case = replace(
        loaded_model.use_case,
        time_column=time_column,
        split_strategy="stratified_random",
    )
    loaded_model.model.predict_proba = Mock(
        return_value=np.array([[0.8, 0.2], [0.3, 0.7]])
    )
    prediction_time = datetime(2026, 2, 1, tzinfo=UTC)
    monkeypatch.setattr(Predictor, "_timestamp", staticmethod(lambda: prediction_time))
    df = pd.DataFrame({"feature": [10, 20]}, index=[101, 205])

    result = Predictor(loaded_model).predict_batch(df, add_prediction_timestamp=True)

    assert result[loaded_model.use_case.event_time_column].tolist() == [
        prediction_time,
        prediction_time,
    ]
    assert loaded_model.use_case.event_time_column not in df
    pd.testing.assert_frame_equal(
        loaded_model.model.predict_proba.call_args.args[0], df
    )


@pytest.mark.unit
def test_predict_batch_opt_in_preserves_existing_event_times(
    mock_model_factory: Callable[..., LoadedModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded_model = mock_model_factory()
    predictor = Predictor(loaded_model)
    timestamps = pd.to_datetime(["2025-01-01"], utc=True)
    df = pd.DataFrame({"feature": [10], "reference_date": timestamps})
    clock = Mock()
    monkeypatch.setattr(predictor, "_timestamp", clock)

    result = predictor.predict_batch(df, add_prediction_timestamp=True)

    pd.testing.assert_series_equal(result["reference_date"], df["reference_date"])
    clock.assert_not_called()


@pytest.mark.unit
def test_timestamp_returns_utc_datetime() -> None:
    ts = Predictor._timestamp()

    assert ts.tzinfo == UTC
