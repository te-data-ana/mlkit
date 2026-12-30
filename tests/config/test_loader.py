import subprocess
import sys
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
def test_loading_tabular_config_does_not_import_forecasting(
    sample_config_yaml: Path,
) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from mlkit.config import load_config\n"
                "load_config(sys.argv[1])\n"
                "assert 'mlkit.forecasting.config' not in sys.modules\n"
                "assert 'mlkit.config.forecasting' not in sys.modules\n"
                "assert 'mlforecast' not in sys.modules\n"
            ),
            str(sample_config_yaml),
        ],
        check=True,
    )


@pytest.mark.unit
def test_load_target_transform_config(sample_config_yaml: Path) -> None:
    raw = yaml.safe_load(sample_config_yaml.read_text())
    raw["target_transform"] = {
        "name": "logit",
        "lower": -2,
        "upper": 3,
        "epsilon": 0.0001,
    }
    sample_config_yaml.write_text(yaml.safe_dump(raw))
    config, _ = load_config(sample_config_yaml)
    assert config.target_transform.name == "logit"
    assert config.target_transform.lower == -2
    assert config.target_transform.upper == 3
    assert config.target_transform.epsilon == 0.0001


@pytest.mark.unit
@pytest.mark.parametrize(
    ("settings", "enabled", "rounds"),
    [({}, True, 50), ({"enabled": False, "stopping_rounds": 7}, False, 7)],
)
def test_load_early_stopping_config(
    sample_config_yaml: Path, settings: dict, enabled: bool, rounds: int
) -> None:
    raw = yaml.safe_load(sample_config_yaml.read_text())
    raw["model"]["early_stopping"] = settings
    sample_config_yaml.write_text(yaml.safe_dump(raw))
    config, _ = load_config(sample_config_yaml)
    assert config.model.early_stopping.enabled is enabled
    assert config.model.early_stopping.stopping_rounds == rounds


@pytest.mark.unit
def test_promotion_config_rejects_negative_min_delta() -> None:
    with pytest.raises(ValueError, match="min_delta"):
        PromotionConfig(min_delta=-0.1)


@pytest.mark.unit
def test_training_rejects_model_seed_in_model_params(
    sample_config_yaml: Path,
) -> None:
    raw = yaml.safe_load(sample_config_yaml.read_text())
    raw["model"]["model_params"]["random_state"] = 3
    sample_config_yaml.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="seeds.model"):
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
            {
                "model_alias": "lgbm",
                "model_params": {},
                "early_stopping": {"enabled": "yes"},
            },
            "boolean",
        ),
        (
            "model",
            {
                "model_alias": "lgbm",
                "model_params": {},
                "early_stopping": {"stopping_rounds": 0},
            },
            "positive integer",
        ),
        (
            "model",
            {"model_alias": "missing", "model_params": {}},
            "Unknown model alias",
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
