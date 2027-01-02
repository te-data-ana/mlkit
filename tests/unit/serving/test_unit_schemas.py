"""Test serving schema validation."""

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from mlkit.serving.schemas import (
    PredictionErrorEvent,
    PredictionEvent,
)


def test_prediction_event_has_default_event_name(
    sample_prediction_event: PredictionEvent,
) -> None:
    prediction_event = sample_prediction_event

    assert prediction_event.event == "prediction"


def test_prediction_error_event_has_default_event_name(
    sample_prediction_error_event: PredictionErrorEvent,
) -> None:
    prediction_error_event = sample_prediction_error_event

    assert prediction_error_event.event == "prediction_error"


@pytest.mark.parametrize(
    "probability",
    [-0.01, 1.01],
)
def test_prediction_event_rejects_invalid_probability(
    prediction_event_factory: Callable[..., PredictionEvent],
    probability: float,
) -> None:
    with pytest.raises(ValidationError):
        prediction_event_factory(
            predicted_probabilities={"0": probability, "1": 0.5},
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1],
)
def test_prediction_event_rejects_invalid_threshold(
    prediction_event_factory: Callable[..., PredictionEvent],
    threshold: float,
) -> None:
    with pytest.raises(ValidationError):
        prediction_event_factory(
            threshold=threshold,
        )


@pytest.mark.parametrize(
    "event_fixture",
    ["sample_prediction_event", "sample_prediction_error_event"],
    ids=["prediction", "prediction-error"],
)
def test_prediction_events_are_immutable(
    request: pytest.FixtureRequest, event_fixture: str
) -> None:
    event: PredictionEvent | PredictionErrorEvent = request.getfixturevalue(
        event_fixture
    )

    with pytest.raises(ValidationError):
        event.request_id = "new-id"


@pytest.mark.parametrize(
    "event_fixture",
    ["sample_prediction_event", "sample_prediction_error_event"],
    ids=["prediction", "prediction-error"],
)
def test_prediction_events_allow_missing_features(
    request: pytest.FixtureRequest, event_fixture: str
) -> None:
    event: PredictionEvent | PredictionErrorEvent = request.getfixturevalue(
        event_fixture
    )

    assert event.features is None
    restored = type(event).model_validate(event.model_dump(exclude={"features"}))
    assert restored.features is None
