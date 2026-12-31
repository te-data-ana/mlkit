"""Tests for online news popularity."""

import numpy as np
import pandas as pd
import pytest
from _case_support import (
    news_pop_record as _record,
)
from pydantic import ValidationError
from sklearn.tree import DecisionTreeRegressor
from use_cases.news_pop import NEWS_POP_USE_CASE

from mlkit.config.schemas import TargetTransformConfig
from mlkit.models.pipelines import build_model_pipeline

pytestmark = pytest.mark.usecase


@pytest.mark.integration
def test_news_target_validation_and_log_transformed_model() -> None:
    frame = pd.DataFrame([_record() | {"n_tokens_title": float(i)} for i in range(8)])
    target = np.arange(8, dtype=float)
    NEWS_POP_USE_CASE.validate(frame.assign(shares=target))
    with pytest.raises(ValidationError):
        NEWS_POP_USE_CASE.validate(frame.assign(shares=-1))
    pipeline = build_model_pipeline(
        model=DecisionTreeRegressor(random_state=42),
        feature_builder=NEWS_POP_USE_CASE.build_feature_builder(),
        target_transform=TargetTransformConfig(name="log1p"),
    )
    pipeline.fit(frame, target)
    np.testing.assert_allclose(pipeline.predict(frame), target)
