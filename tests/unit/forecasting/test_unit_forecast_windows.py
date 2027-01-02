"""Test forecasting window generation and handling."""

import pytest

from mlkit.config.forecasting import ForecastFeatures
from mlkit.forecasting.windows import feature_history, validation_window_starts


@pytest.mark.parametrize(
    ("length", "horizon", "count", "step", "expected"),
    [(20, 6, 3, 2, [10, 12, 14]), (20, 6, 3, 8, [-2, 6, 14]), (6, 6, 1, 6, [0])],
)
def test_validation_window_starts_align_to_series_end(
    length: int, horizon: int, count: int, step: int, expected: list[int]
) -> None:
    assert validation_window_starts(length, horizon, count, step) == expected


@pytest.mark.parametrize("values", [(1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, -1)])
def test_window_starts_reject_invalid_values(values: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError):
        validation_window_starts(*values)


def test_feature_history_reports_unknown_data_dependent_transform() -> None:
    features = ForecastFeatures.model_validate(
        {"lags": [4], "target_transforms": [{"name": "LocalBoxCox"}]}
    )
    result = feature_history(features)
    assert result.minimum is None
    assert result.lower_bound == 4
    assert "LocalBoxCox" in result.unknown_reasons[0]


def test_feature_history_reports_impossible_single_sample_std() -> None:
    features = ForecastFeatures.model_validate(
        {
            "lag_transforms": {
                "RollingStd": [{"lags": [1], "params": {"window_size": 1}}]
            }
        }
    )
    assert feature_history(features).minimum is None
