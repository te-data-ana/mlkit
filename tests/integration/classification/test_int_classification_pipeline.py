"""Test fitting and prediction behavior of classification pipelines."""

from typing import Any

import pytest
from pandas import DataFrame, Series
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from mlkit.models import IdentityFeatureBuilder, build_model_pipeline


@pytest.fixture
def sample_training_data(
    sample_features_df: DataFrame, sample_training_df: DataFrame
) -> tuple[DataFrame, Series]:
    X = sample_features_df.copy()
    y = sample_training_df.loc[X.index, "label"].copy()
    return X, y


@pytest.mark.smoke
def test_classifier_pipeline_predicts_after_fitting(
    sample_training_data: tuple[Any, Series],
) -> None:
    X, y = sample_training_data
    classifier = LogisticRegression()
    pipeline = build_model_pipeline(
        model=classifier,
        feature_builder=IdentityFeatureBuilder(),
    )
    assert pipeline.named_steps["model"] is classifier

    # Verify the pipeline rejects prediction before it has been fitted.
    with pytest.raises(NotFittedError):
        pipeline.predict(X)

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert len(predictions) == len(X)
    assert set(predictions).issubset({0, 1})
