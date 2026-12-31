"""Tests for forecast configuration and declarative features."""

import pytest
from pydantic import ValidationError

from mlkit.config.forecasting import ForecastFeatures, FourierSpec
from mlkit.forecasting.config import ForecastConfig, ForecastWindowConfig


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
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
def test_invalid_features_fail(features: dict) -> None:
    with pytest.raises(ValidationError):
        ForecastFeatures.model_validate(features)


@pytest.mark.unit
def test_forecast_config_requires_valid_minimum_history() -> None:
    base = {
        "use_case": "sample",
        "model": {"model_alias": "linreg"},
    }
    for history in (True, 0, 2):
        with pytest.raises(ValidationError):
            ForecastConfig.model_validate(
                {
                    **base,
                    "forecast": {
                        "min_history": history,
                        "season_length": 3,
                        "features": {"lags": [3]},
                    },
                }
            )


@pytest.mark.unit
def test_forecast_tuning_defaults_and_validation() -> None:
    config = {
        "use_case": "sample",
        "model": {"model_alias": "ridge"},
        "forecast": {"min_history": 3, "season_length": 3, "features": {"lags": [3]}},
    }
    default = ForecastConfig.model_validate(config)
    assert not default.tuning.enabled
    assert default.tuning.metric == "mae"
    enabled = ForecastConfig.model_validate({**config, "tuning": {"enabled": True}})
    assert enabled.tuning.enabled
    assert enabled.tuning.metric == "mae"
    for tuning in (
        {"metric": "roc_auc"},
        {"n_splits": 1},
        {"n_trials": True},
        {"enabled": "true"},
        {"unknown": 1},
    ):
        with pytest.raises(ValidationError):
            ForecastConfig.model_validate({**config, "tuning": tuning})


@pytest.mark.unit
def test_forecast_lightgbm_early_stopping_config() -> None:
    config = {
        "use_case": "sample",
        "model": {"model_alias": "lgbm"},
        "forecast": {"min_history": 3, "season_length": 3, "features": {"lags": [3]}},
    }
    stopping = ForecastConfig.model_validate(config).model.early_stopping
    assert stopping.model_dump() == {
        "enabled": True,
        "n_windows": 2,
        "eval_every": 10,
        "early_stopping_evals": 2,
        "early_stopping_pct": 0.01,
    }
    configured = ForecastConfig.model_validate(
        config
        | {
            "model": {
                "model_alias": "lgbm",
                "early_stopping": {
                    "enabled": False,
                    "n_windows": 3,
                    "eval_every": 3,
                    "early_stopping_evals": 4,
                    "early_stopping_pct": 0,
                },
            }
        }
    ).model.early_stopping
    assert not configured.enabled
    assert configured.n_windows == 3
    assert configured.eval_every == 3
    for settings in (
        {"enabled": "true"},
        {"n_windows": 0},
        {"eval_every": 0},
        {"eval_every": True},
        {"early_stopping_evals": 0},
        {"early_stopping_pct": -0.1},
        {"early_stopping_pct": float("inf")},
        {"early_stopping_pct": "0.1"},
        {"unknown": 1},
    ):
        with pytest.raises(ValidationError):
            ForecastConfig.model_validate(
                config | {"model": {"model_alias": "lgbm", "early_stopping": settings}}
            )


@pytest.mark.unit
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "12"])
def test_forecast_preparation_rejects_invalid_gap_limits(value: object) -> None:
    config = {
        "use_case": "sample",
        "model": {"model_alias": "ridge"},
        "forecast": {"min_history": 3, "season_length": 3, "features": {}},
        "preparation": {"max_target_gap": value},
    }
    with pytest.raises(ValidationError, match="max_target_gap"):
        ForecastConfig.model_validate(config)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("seeds", "expected"),
    [
        ({}, ("inherit", "inherit")),
        ({"training": 0, "model": 2**32 - 1}, (0, 2**32 - 1)),
        ({"training": "inherit", "model": 7}, ("inherit", 7)),
    ],
)
def test_forecast_seed_overrides(seeds: dict, expected: tuple) -> None:
    config = ForecastConfig.model_validate(
        {
            "use_case": "sample",
            "model": {"model_alias": "ridge"},
            "forecast": {"min_history": 3, "season_length": 3, "features": {}},
            "seeds": seeds,
        }
    )
    assert (config.seeds.training, config.seeds.model) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid",
    [
        {"random_state": True},
        {"random_state": -1},
        {"random_state": 2**32},
        {"seeds": {"training": True}},
        {"seeds": {"training": -1}},
        {"seeds": {"model": 2**32}},
        {"seeds": {"model": "42"}},
        {"seeds": {"model": None}},
        {"seeds": {"split": "inherit"}},
        {"model": {"model_alias": "ridge", "model_params": {"random_state": 1}}},
    ],
)
def test_forecast_seed_validation(invalid: dict) -> None:
    config = {
        "use_case": "sample",
        "model": {"model_alias": "ridge"},
        "forecast": {"min_history": 3, "season_length": 3, "features": {}},
    }
    with pytest.raises(ValidationError):
        ForecastConfig.model_validate(config | invalid)


@pytest.mark.unit
@pytest.mark.parametrize("n_jobs", [0, -2, True, 1.5])
def test_forecast_training_rejects_invalid_job_budgets(n_jobs: object) -> None:
    config = {
        "use_case": "sample",
        "model": {"model_alias": "linreg"},
        "training": {"n_jobs": n_jobs},
        "forecast": {"min_history": 3, "season_length": 3, "features": {"lags": [3]}},
    }
    with pytest.raises(ValidationError, match="training.n_jobs"):
        ForecastConfig.model_validate(config)


@pytest.mark.unit
@pytest.mark.parametrize("n_jobs", [1, 4, -1])
def test_forecast_training_accepts_valid_job_budgets(n_jobs: int) -> None:
    config = {
        "use_case": "sample",
        "model": {"model_alias": "linreg"},
        "training": {"n_jobs": n_jobs},
        "forecast": {"min_history": 3, "season_length": 3, "features": {"lags": [3]}},
    }
    validated = ForecastConfig.model_validate(config)
    assert validated.training.n_jobs == n_jobs


@pytest.mark.unit
@pytest.mark.parametrize(
    "settings",
    [
        {"season_length": 0},
        {"season_length": True},
        {"num_validation_windows": 0},
        {"step_size": 0},
        {"step_size": True},
        {"refit_every": 0},
        {"refit_every": False},
    ],
)
def test_invalid_forecast_evaluation_settings(settings: dict) -> None:
    config = {
        "use_case": "sample",
        "model": {"model_alias": "linreg"},
        "forecast": {
            "min_history": 3,
            "season_length": 3,
            "features": {"lags": [3]},
        }
        | settings,
    }
    with pytest.raises(ValidationError):
        ForecastConfig.model_validate(config)


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid",
    [
        {"dataset_id": 0},
        {"dataset_id": True},
        {"preparation": {"time_format": " "}},
        {"preparation": {"time_format": "%Y", "extra": 1}},
        {"training": {"extra": 1}},
        {"registration": {"extra": 1}},
        {"model": {"model_alias": "linreg", "extra": 1}},
        {"model_alias": "linreg"},
    ],
)
def test_forecast_config_rejects_invalid_grouped_fields(invalid: dict) -> None:
    config = {
        "use_case": "sample",
        "model": {"model_alias": "linreg"},
        "forecast": {"min_history": 3, "season_length": 3, "features": {"lags": [3]}},
    }
    with pytest.raises(ValidationError):
        ForecastConfig.model_validate(config | invalid)


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
@pytest.mark.parametrize(
    "window",
    [
        {"start": "2020-01-01"},
        {"end": "2020-01-01"},
        {"start": "2020-02-01", "end": "2020-01-01"},
        {"start": "not a date", "end": "2020-01-01"},
    ],
)
def test_forecast_window_rejects_invalid_ranges(window: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        ForecastWindowConfig.model_validate(window)


@pytest.mark.unit
def test_forecast_window_accepts_unquoted_yaml_dates() -> None:
    import yaml

    window = ForecastWindowConfig.model_validate(
        yaml.safe_load("start: 2020-01-01\nend: 2020-01-31")
    )
    assert (window.start, window.end) == ("2020-01-01", "2020-01-31")


@pytest.mark.unit
def test_forecast_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ForecastConfig.model_validate(
            {
                "use_case": "sample",
                "model": {"model_alias": "linreg"},
                "forecast": {"min_history": 12, "season_length": 6, "features": {}},
                "unknown": True,
            }
        )
