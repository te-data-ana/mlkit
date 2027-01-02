"""Test forecasting feature configuration."""

import pytest
from pydantic import ValidationError

from mlkit.config.forecasting import ForecastFeatures, FourierSpec


def test_transform_grid_expands_without_unintended_combinations() -> None:
    features = ForecastFeatures.model_validate(
        {
            "lags": [1],
            "lag_transforms": {
                "RollingMean": [
                    {"lags": [1, 3], "grid": {"window_size": [2, 4]}},
                    {"lags": [5], "params": {"window_size": 4}},
                ]
            },
            "target_transforms": [
                {"name": "Differences", "params": {"differences": [2, 3]}},
                {"name": "LocalStandardScaler"},
            ],
        }
    )
    params, effective = features.compile()
    assert {
        lag: [transform.window_size for transform in transforms]
        for lag, transforms in params["lag_transforms"].items()
    } == {1: [2, 4], 3: [2, 4], 5: [4]}
    assert [type(t).__name__ for t in params["target_transforms"]] == [
        "Differences",
        "LocalStandardScaler",
    ]
    assert effective["target_transforms"][0]["params"]["differences"] == [2, 3]
    with pytest.raises(ValueError, match="cover configured lags"):
        features.validate_history(4)


def test_fourier_specs_are_parsed_and_serialized_with_features() -> None:
    features = ForecastFeatures.model_validate(
        {"fourier": [{"season_length": 24, "k": 3}]}
    )

    assert features.fourier == [FourierSpec(season_length=24, k=3)]
    assert features.fourier_feature_columns == (
        "sin1_24",
        "sin2_24",
        "sin3_24",
        "cos1_24",
        "cos2_24",
        "cos3_24",
    )
    _, effective = features.compile()
    assert effective["fourier"] == [{"season_length": 24, "k": 3}]


@pytest.mark.parametrize(
    "features",
    [
        {"freq": "D"},
        {"fourier": [{"season_length": 0, "k": 1}]},
        {"fourier": [{"season_length": 12, "k": 6}]},
        {
            "fourier": [
                {"season_length": 12, "k": 1},
                {"season_length": 24, "k": 2},
            ]
        },
        {
            "fourier": [{"season_length": 12, "k": 1}],
            "date_features": ["sin1_12"],
        },
        {"lags": [True]},
        {"lags": [0]},
        {"date_features": [1]},
        {"lag_transforms": {"Unknown": [{"lags": [1]}]}},
        {
            "lag_transforms": {
                "RollingMean": [{"lags": [1], "grid": {"window_size": []}}]
            }
        },
        {
            "lag_transforms": {
                "RollingMean": [{"lags": [1], "params": {"window_size": 0}}]
            }
        },
        {"lag_transforms": {"RollingMean": [{"lags": [1], "params": {"oops": 1}}]}},
        {
            "lag_transforms": {
                "RollingMean": [
                    {
                        "lags": [1],
                        "params": {"window_size": 2},
                        "grid": {"window_size": [3]},
                    }
                ]
            }
        },
        {
            "lag_transforms": {
                "RollingMean": [{"lags": [1], "grid": {"window_size": [2, 2]}}]
            }
        },
        {
            "target_transforms": [
                {"name": "Differences", "params": {"differences": [True]}}
            ]
        },
    ],
)
def test_forecast_features_reject_invalid_configuration(features: dict) -> None:
    with pytest.raises(ValidationError):
        ForecastFeatures.model_validate(features)


def test_additional_transform_families_and_literal_parameters() -> None:
    features = ForecastFeatures.model_validate(
        {
            "lag_transforms": {
                "SeasonalRollingQuantile": [
                    {
                        "lags": [1, 3],
                        "params": {"season_length": 2, "p": 0.0},
                        "grid": {"window_size": [2, 4]},
                    }
                ],
                "ExpandingMean": [{"lags": [1]}],
            },
            "target_transforms": [
                {"name": "LocalRobustScaler", "params": {"scale": "mad"}}
            ],
        }
    )
    compiled, _ = features.compile()
    assert [type(item).__name__ for item in compiled["lag_transforms"][1]] == [
        "SeasonalRollingQuantile",
        "SeasonalRollingQuantile",
        "ExpandingMean",
    ]
    assert type(compiled["target_transforms"][0]).__name__ == "LocalRobustScaler"


@pytest.mark.parametrize(
    "spec",
    [
        {"RollingQuantile": [{"lags": [1], "params": {"window_size": 2, "p": -0.1}}]},
        {"ExponentiallyWeightedMean": [{"lags": [1], "params": {"alpha": 0}}]},
        {
            "RollingMean": [
                {"lags": [1], "params": {"window_size": 2, "min_samples": 3}}
            ]
        },
    ],
)
def test_invalid_transform_parameters_are_rejected(spec: dict) -> None:
    with pytest.raises(ValidationError):
        ForecastFeatures.model_validate({"lag_transforms": spec})
