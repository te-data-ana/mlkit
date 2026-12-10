"""Tests for configurable regression target transformations."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from mlkit.config.schemas import TargetTransformConfig
from mlkit.evaluation.feature_importance import _transformed
from mlkit.models import IdentityFeatureBuilder, build_model_pipeline
from mlkit.models.target_transform import TargetTransformer


@pytest.mark.unit
@pytest.mark.parametrize(
    "config",
    [
        TargetTransformConfig(name="log1p"),
        TargetTransformConfig(
            name="custom", forward="numpy:log1p", inverse="numpy:expm1"
        ),
    ],
)
def test_log_transform_inverts_predictions(config: TargetTransformConfig) -> None:
    X = pd.DataFrame({"value": [0.0, 1.0, 2.0, 3.0]})
    pipeline = build_model_pipeline(
        model=DummyRegressor(),
        feature_builder=IdentityFeatureBuilder(),
        target_transform=config,
    ).fit(X, [0.0, 0.0, 3.0, 3.0])
    np.testing.assert_allclose(pipeline.predict(X), 1.0)
    transformed_X, adapter = _transformed(pipeline, pipeline, X)
    np.testing.assert_allclose(adapter.predict(transformed_X), pipeline.predict(X))


@pytest.mark.unit
def test_log_transform_requires_positive_targets_and_inverts_predictions() -> None:
    X = pd.DataFrame({"value": [0.0, 1.0, 2.0, 3.0]})
    pipeline = build_model_pipeline(
        DummyRegressor(),
        IdentityFeatureBuilder(),
        target_transform=TargetTransformConfig(name="log"),
    ).fit(X, [1.0, 1.0, 9.0, 9.0])
    np.testing.assert_allclose(pipeline.predict(X), 3.0)
    transformed_X, adapter = _transformed(pipeline, pipeline, X)
    np.testing.assert_allclose(adapter.predict(transformed_X), pipeline.predict(X))
    for invalid in (0.0, -1.0):
        with pytest.raises(ValueError, match="strictly positive"):
            pipeline.fit(X, [1.0, 1.0, 9.0, invalid])


@pytest.mark.unit
@pytest.mark.parametrize("value", [-1000.0, 1000.0])
def test_log_inverse_rejects_underflow_and_overflow(value: float) -> None:
    with pytest.raises(ValueError, match="finite and strictly positive"):
        TargetTransformer("log").inverse_transform([[value]])


@pytest.mark.unit
def test_logit_boundaries_and_out_of_range_values() -> None:
    transformer = TargetTransformer("logit", lower=10, upper=20, epsilon=0.0001)
    values = np.array([[10.0], [15.0], [20.0]])
    restored = transformer.inverse_transform(transformer.fit_transform(values))
    np.testing.assert_allclose(restored.ravel(), [10.001, 15.0, 19.999])
    with pytest.raises(ValueError, match="within the configured bounds"):
        transformer.transform([[9.99]])
    with pytest.raises(ValueError, match="within the configured bounds"):
        transformer.transform([[20.01]])

    X = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    pipeline = build_model_pipeline(
        DecisionTreeRegressor(),
        IdentityFeatureBuilder(),
        target_transform=TargetTransformConfig(name="logit", lower=10, upper=20),
    ).fit(X, [10, 15, 20])
    assert np.all((pipeline.predict(X) >= 10) & (pipeline.predict(X) <= 20))


@pytest.mark.unit
def test_invalid_targets_and_classifier_are_rejected() -> None:
    X = pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(ValueError, match="nonnegative"):
        build_model_pipeline(
            DummyRegressor(),
            IdentityFeatureBuilder(),
            target_transform=TargetTransformConfig(name="log1p"),
        ).fit(X, [0, -0.5])
    with pytest.raises(ValueError, match="only supported for regression"):
        build_model_pipeline(
            LogisticRegression(),
            IdentityFeatureBuilder(),
            target_transform=TargetTransformConfig(name="log1p"),
        )


@pytest.mark.unit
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
def test_invalid_transform_config(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TargetTransformConfig(**kwargs)


@pytest.mark.unit
def test_custom_transform_rejects_bad_output() -> None:
    transformer = TargetTransformer(
        "custom", forward="numpy:sum", inverse="numpy:expm1"
    )
    with pytest.raises(ValueError, match="unchanged shape"):
        transformer.fit([[0.0], [1.0]])
