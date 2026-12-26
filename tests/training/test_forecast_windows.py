import warnings

import numpy as np
import pandas as pd
import pytest
from mlforecast import MLForecast
from sklearn.linear_model import LinearRegression

from mlkit.config.forecasting import ForecastFeatures
from mlkit.training.forecast_windows import feature_history, validation_window_starts


@pytest.mark.unit
@pytest.mark.parametrize(
    ("length", "horizon", "count", "step", "expected"),
    [(20, 6, 3, 2, [10, 12, 14]), (20, 6, 3, 8, [-2, 6, 14]), (6, 6, 1, 6, [0])],
)
def test_window_starts(
    length: int, horizon: int, count: int, step: int, expected: list[int]
) -> None:
    assert validation_window_starts(length, horizon, count, step) == expected


@pytest.mark.unit
@pytest.mark.parametrize("values", [(1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, -1)])
def test_window_starts_reject_invalid_values(values: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError):
        validation_window_starts(*values)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("spec", "minimum"),
    [
        ({"lags": [3]}, 3),
        (
            {
                "lag_transforms": {
                    "RollingMean": [{"lags": [2], "grid": {"window_size": [2, 4]}}]
                }
            },
            5,
        ),
        (
            {
                "lag_transforms": {
                    "RollingStd": [
                        {"lags": [2], "params": {"window_size": 4, "min_samples": 1}}
                    ]
                }
            },
            3,
        ),
        (
            {
                "lag_transforms": {
                    "SeasonalRollingMean": [
                        {
                            "lags": [2],
                            "params": {
                                "season_length": 3,
                                "window_size": 4,
                                "min_samples": 2,
                            },
                        }
                    ]
                }
            },
            5,
        ),
        ({"lag_transforms": {"ExpandingMean": [{"lags": [2]}]}}, 3),
        (
            {
                "lag_transforms": {
                    "ExpandingQuantile": [{"lags": [2], "params": {"p": 0.5}}]
                }
            },
            2,
        ),
        (
            {
                "lags": [3],
                "target_transforms": [
                    {"name": "Differences", "params": {"differences": [2, 3]}},
                    {"name": "LocalStandardScaler"},
                ],
            },
            8,
        ),
        (
            {
                "lag_transforms": {
                    "SeasonalRollingMean": [
                        {
                            "lags": [1],
                            "params": {"season_length": 3, "window_size": 4},
                        }
                    ]
                },
                "target_transforms": [
                    {"name": "Differences", "params": {"differences": [3]}},
                    {"name": "LocalStandardScaler"},
                ],
            },
            13,
        ),
        (
            {
                "lags": [2],
                "target_transforms": [
                    {"name": "Differences", "params": {"differences": [2]}},
                    {"name": "Differences", "params": {"differences": [3]}},
                ],
            },
            7,
        ),
    ],
)
def test_feature_history_matches_prediction_boundary(spec: dict, minimum: int) -> None:
    features = ForecastFeatures.model_validate(spec)
    assert feature_history(features).minimum == minimum

    def frame(n: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "unique_id": "a",
                "ds": pd.date_range("2020-01-01", periods=n, freq="h"),
                "y": (np.arange(n, dtype=float) + 2) ** 1.4,
            }
        )

    params, _ = features.compile()
    model = MLForecast(models=[LinearRegression()], freq="h", **params).fit(frame(50))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert np.isfinite(model.predict(2, new_df=frame(minimum)).iloc[0, -1])
        with pytest.raises((ValueError, IndexError)):
            model.predict(2, new_df=frame(minimum - 1))


@pytest.mark.unit
def test_feature_history_reports_unknown_data_dependent_transform() -> None:
    features = ForecastFeatures.model_validate(
        {"lags": [4], "target_transforms": [{"name": "LocalBoxCox"}]}
    )
    result = feature_history(features)
    assert result.minimum is None
    assert result.lower_bound == 4
    assert "LocalBoxCox" in result.unknown_reasons[0]


@pytest.mark.unit
def test_feature_history_reports_impossible_single_sample_std() -> None:
    features = ForecastFeatures.model_validate(
        {
            "lag_transforms": {
                "RollingStd": [{"lags": [1], "params": {"window_size": 1}}]
            }
        }
    )
    assert feature_history(features).minimum is None
