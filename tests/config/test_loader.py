from pathlib import Path

import pytest
import yaml

from mlkit.config import load_config
from mlkit.config.schemas import PromotionConfig


@pytest.mark.unit
def test_load_config_returns_config_and_resolved_path(sample_config_yaml: Path) -> None:
    config, path = load_config(file=sample_config_yaml)

    assert config.tuning.n_trials == 50
    assert config.calibration.n_splits == 3
    assert sum(config.promotion.metric_weights.values()) > 0
    assert path == sample_config_yaml


@pytest.mark.unit
@pytest.mark.parametrize(
    "use_case",
    ["churn", "diabetes", "iot_network", "mushroom", "phishing", "students"],
)
def test_shipped_training_configs_have_valid_settings(
    use_case: str,
) -> None:
    config_file = (
        Path(__file__).resolve().parents[2] / "pipeline" / use_case / "params.yaml"
    )
    config, _ = load_config(file=config_file)
    raw_config = yaml.safe_load(config_file.read_text(encoding="utf-8"))

    assert config.use_case == use_case
    assert type(config.model.classifier_params) is dict
    assert type(config.register_model) is bool
    assert type(config.promotion.enabled) is bool
    assert raw_config["random_state"] == config.random_state
    assert config.tuning.n_trials >= 1
    assert config.calibration.n_splits >= 2
    assert sum(config.promotion.metric_weights.values()) > 0


@pytest.mark.unit
def test_promotion_config_rejects_negative_min_delta() -> None:
    with pytest.raises(ValueError, match="min_delta"):
        PromotionConfig(min_delta=-0.1)


@pytest.mark.unit
def test_training_rejects_classifier_seed_in_model_params(
    sample_config_yaml: Path,
) -> None:
    raw = yaml.safe_load(sample_config_yaml.read_text())
    raw["model"]["classifier_params"]["random_state"] = 3
    sample_config_yaml.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="seeds.classifier"):
        load_config(file=sample_config_yaml)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("tuning", {"enabled": "false"}, "boolean"),
        ("feature_selection", {"enabled": "false"}, "boolean"),
        ("feature_selection", {"threshold": float("inf")}, "finite"),
        ("shap", {"max_samples": 0}, "positive"),
        ("calibration", {"method": "temperature"}, "calibration.method"),
        ("training", {"n_jobs": 0}, "n_jobs"),
        (
            "model",
            {"classifier": "missing", "classifier_params": {}},
            "Unknown classifier",
        ),
        ("seeds", {"training": -1}, "Invalid seed"),
        ("promotion", {"enabld": True}, "enabld"),
        ("preprocessing", {"numeric_impute_strategy": "typo"}, "imputation"),
        ("registration", [], "mapping"),
    ],
)
def test_invalid_experiment_configuration_fails(
    sample_config_yaml: Path, field: str, value: object, error: str
) -> None:
    raw = yaml.safe_load(sample_config_yaml.read_text())
    raw[field] = value
    sample_config_yaml.write_text(yaml.safe_dump(raw))
    with pytest.raises((ValueError, TypeError), match=error):
        load_config(sample_config_yaml)


@pytest.mark.unit
def test_external_relative_config_path(
    sample_config_yaml: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(sample_config_yaml.parent)
    config, path = load_config(Path("training.yaml"))
    assert path == sample_config_yaml
    assert config.use_case == "binary_uc"
