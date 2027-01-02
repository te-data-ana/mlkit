"""Test forecasting configuration."""

import pytest
from pydantic import ValidationError

from mlkit.forecasting.config import ForecastConfig, ForecastWindowConfig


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


def test_forecast_tuning_uses_defaults_and_rejects_invalid_settings() -> None:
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


def test_lightgbm_stopping_uses_defaults_and_rejects_invalid_settings() -> None:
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


@pytest.mark.parametrize(
    ("seeds", "expected"),
    [
        ({}, ("inherit", "inherit")),
        ({"training": 0, "model": 2**32 - 1}, (0, 2**32 - 1)),
        ({"training": "inherit", "model": 7}, ("inherit", 7)),
    ],
)
def test_forecast_config_preserves_seed_overrides(seeds: dict, expected: tuple) -> None:
    config = ForecastConfig.model_validate(
        {
            "use_case": "sample",
            "model": {"model_alias": "ridge"},
            "forecast": {"min_history": 3, "season_length": 3, "features": {}},
            "seeds": seeds,
        }
    )
    assert (config.seeds.training, config.seeds.model) == expected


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
def test_forecast_config_rejects_invalid_seed_settings(invalid: dict) -> None:
    config = {
        "use_case": "sample",
        "model": {"model_alias": "ridge"},
        "forecast": {"min_history": 3, "season_length": 3, "features": {}},
    }
    with pytest.raises(ValidationError):
        ForecastConfig.model_validate(config | invalid)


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
def test_forecast_config_rejects_invalid_evaluation_settings(settings: dict) -> None:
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


def test_forecast_window_accepts_unquoted_yaml_dates() -> None:
    import yaml

    window = ForecastWindowConfig.model_validate(
        yaml.safe_load("start: 2020-01-01\nend: 2020-01-31")
    )
    assert (window.start, window.end) == ("2020-01-01", "2020-01-31")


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
