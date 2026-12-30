"""Checks for the bundled use-case configurations."""

from pathlib import Path

import pytest
import yaml

from mlkit.config import load_config
from mlkit.config.forecasting import FourierSpec
from mlkit.forecasting.config import ForecastConfig


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize(
    "use_case",
    ["churn", "diabetes", "iot_network", "mushroom", "phishing", "students"],
)
def test_shipped_training_configs_have_valid_settings(use_case: str) -> None:
    config_file = (
        Path(__file__).resolve().parents[2] / "pipeline" / use_case / "params.yaml"
    )
    config, _ = load_config(file=config_file)
    raw_config = yaml.safe_load(config_file.read_text(encoding="utf-8"))

    assert config.use_case == use_case
    assert type(config.model.model_params) is dict
    assert type(config.register_model) is bool
    assert type(config.promotion.enabled) is bool
    assert raw_config["random_state"] == config.random_state
    assert config.tuning.n_trials >= 1
    assert config.calibration.n_splits >= 2
    assert sum(config.promotion.metric_weights.values()) > 0


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize(
    ("use_case", "specs"),
    [
        ("b_demand", [(24, 3), (168, 3)]),
        ("energy", [(96, 3), (672, 3)]),
        ("power_cons", [(144, 3), (1008, 3)]),
        ("traffic", [(24, 3), (168, 3)]),
    ],
)
def test_forecast_configs_define_fourier_features(
    use_case: str, specs: list[tuple[int, int]]
) -> None:
    config_file = (
        Path(__file__).resolve().parents[2] / "pipeline" / use_case / "params.yaml"
    )
    config = ForecastConfig.model_validate(
        yaml.safe_load(config_file.read_text(encoding="utf-8"))
    )

    assert config.forecast.features.fourier == [
        FourierSpec(season_length=season_length, k=k) for season_length, k in specs
    ]
