"""Tracking facts for regression target transformations."""

from mlkit.config.schemas import TargetTransformConfig


def target_transform_facts(config: TargetTransformConfig) -> dict[str, str | float]:
    """Return the configured transformation and its applicable settings.

    Args:
        config: Target transformation used for training.

    Returns:
        The transformation name and settings relevant to its type.
    """
    facts: dict[str, str | float] = {"name": config.name}
    if config.name == "logit":
        facts.update(
            lower=config.lower,
            upper=config.upper,
            epsilon=config.epsilon,
        )
    elif config.name == "custom":
        if config.forward is None or config.inverse is None:
            raise ValueError("Custom target transformation paths are required.")
        facts.update(forward=config.forward, inverse=config.inverse)
    return facts
