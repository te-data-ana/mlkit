"""Test configuration schema validation."""

import pytest

from mlkit.config.schemas import PromotionConfig, TargetTransformConfig


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "unknown"},
        {"name": "logit", "lower": 1, "upper": 1},
        {"name": "logit", "epsilon": 0.5},
        {"name": "logit", "epsilon": 1e-320},
        {"name": "custom", "forward": "numpy:log1p"},
        {"name": "none", "inverse": "numpy:expm1"},
    ],
)
def test_target_transform_config_rejects_invalid_parameters(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TargetTransformConfig(**kwargs)


def test_promotion_config_rejects_negative_min_delta() -> None:
    with pytest.raises(ValueError, match="min_delta"):
        PromotionConfig(min_delta=-0.1)
