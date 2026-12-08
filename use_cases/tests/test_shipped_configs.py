"""Checks for the bundled use-case configurations."""

from pathlib import Path

import pytest
import yaml

from mlkit.config import load_config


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
