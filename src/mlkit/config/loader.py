"""Load YAML configuration into validated training settings."""

from pathlib import Path
from typing import Any

import yaml

from mlkit.config.schemas import (
    CalibrationConfig,
    EarlyStoppingConfig,
    FeatureSelectionConfig,
    ModelConfig,
    PreprocessingConfig,
    PromotionConfig,
    ShapConfig,
    TargetTransformConfig,
    TrainingConfig,
    TrainingSeedOverrides,
)
from mlkit.config.seeds import validate_seed
from mlkit.config.tuning import TuningConfig


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    """Read an optional configuration section as a mapping.

    Args:
        raw: Parsed configuration.
        name: Section name.

    Returns:
        The section mapping, or an empty mapping when absent.

    Raises:
        TypeError: If the section is not a mapping.
    """
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise TypeError(f"Configuration section '{name}' must be a mapping.")
    return value


def _seed(value: Any, name: str) -> int | None:
    """Parse a seed override and identify invalid values by configuration name.

    Args:
        value: Integer seed or the literal ``inherit``.
        name: Configuration name to include in errors.

    Returns:
        Validated seed, or None when the root seed is inherited.

    Raises:
        ValueError: If the value is not a valid override.
    """
    if value == "inherit":
        return None
    try:
        return validate_seed(value)
    except ValueError as exc:
        raise ValueError(f"Invalid seed '{name}': {exc}") from exc


def load_config(
    file: str | Path,
) -> tuple[TrainingConfig, Path]:
    """Load a YAML training configuration into typed dataclasses.

    Args:
        file: Path to the experiment configuration.

    Returns:
        A tuple containing the parsed ``TrainingConfig`` and the configuration
        file path used to load it.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        TypeError: If a section has the wrong type or unexpected fields.
        ValueError: If required settings are missing or invalid.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    config_file_path = Path(file).expanduser().resolve()
    with config_file_path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise TypeError(f"Configuration '{config_file_path}' must be a mapping.")
    allowed = {
        "use_case",
        "dataset_id",
        "random_state",
        "seeds",
        "split",
        "model",
        "preprocessing",
        "target_transform",
        "training",
        "tuning",
        "feature_selection",
        "shap",
        "calibration",
        "registration",
        "promotion",
        "monitoring",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(
            f"Unknown configuration fields: {', '.join(sorted(map(str, unknown)))}."
        )
    use_case = raw.get("use_case")
    if not isinstance(use_case, str) or not use_case:
        raise ValueError("Configuration use_case must be nonempty text.")
    split = _section(raw, "split")
    split_name = split.get("name")
    if not isinstance(split_name, str) or not split_name:
        raise ValueError("Configuration split.name must be nonempty text.")
    seeds = _section(raw, "seeds")
    unknown_seeds = set(seeds) - {
        "preparation",
        "split",
        "training",
        "model",
        "monitoring",
    }
    if unknown_seeds:
        raise ValueError(f"Unknown seeds: {', '.join(sorted(unknown_seeds))}.")
    for name, value in seeds.items():
        _seed(value, name)
    from mlkit.models.catalog import MODEL_CATALOG

    model_section = _section(raw, "model")
    model_values = dict(model_section)
    early_stopping = _section(model_values, "early_stopping")
    model_values["early_stopping"] = EarlyStoppingConfig(**early_stopping)
    model = ModelConfig(**model_values)
    if model.model_alias not in MODEL_CATALOG:
        raise ValueError(f"Unknown model alias '{model.model_alias}'.")
    training = _section(raw, "training")
    registration = _section(raw, "registration")
    if set(training) - {"n_jobs"} or set(registration) - {"enabled"}:
        raise ValueError("Unknown training or registration configuration field.")
    return TrainingConfig(
        model=model,
        use_case=use_case,
        split_name=split_name,
        n_jobs=training.get("n_jobs", 1),
        register_model=registration.get("enabled", False),
        random_state=raw.get("random_state", 26),
        seed_overrides=TrainingSeedOverrides(
            training=_seed(seeds.get("training", "inherit"), "training"),
            model=_seed(seeds.get("model", "inherit"), "model"),
        ),
        preprocessing=PreprocessingConfig(**_section(raw, "preprocessing")),
        target_transform=TargetTransformConfig(**_section(raw, "target_transform")),
        tuning=TuningConfig(**_section(raw, "tuning")),
        feature_selection=FeatureSelectionConfig(**_section(raw, "feature_selection")),
        shap=ShapConfig(**_section(raw, "shap")),
        calibration=CalibrationConfig(**_section(raw, "calibration")),
        promotion=PromotionConfig(**_section(raw, "promotion")),
    ), config_file_path
