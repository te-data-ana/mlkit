"""Tests for online news popularity."""

import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError
from sklearn.tree import DecisionTreeRegressor
from use_cases.news_pop import NEWS_POP_USE_CASE, NewsPopInputFeatures

from mlkit.config.schemas import TargetTransformConfig
from mlkit.models.pipelines import build_model_pipeline

pytestmark = pytest.mark.usecase


def _record() -> dict[str, float]:
    return {name: 0.0 for name in NewsPopInputFeatures.model_fields}


@pytest.mark.unit
def test_news_features_accept_source_quirks_and_reject_invalid_values() -> None:
    record = _record() | {"n_unique_tokens": 701.0, "kw_min_min": -1.0}
    NewsPopInputFeatures.model_validate(record)
    for field, value in (
        ("weekday_is_monday", 2),
        ("lda_00", 1.1),
        ("global_sentiment_polarity", -1.1),
        ("n_tokens_title", float("inf")),
    ):
        with pytest.raises(ValidationError):
            NewsPopInputFeatures.model_validate(record | {field: value})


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


@pytest.mark.unit
def test_news_pipeline_uses_api_sample_and_log_transform() -> None:
    directory = Path(__file__).resolve().parents[3] / "pipeline" / "news_pop"
    params = yaml.safe_load((directory / "params.yaml").read_text())
    monitoring = yaml.safe_load((directory / "monitoring/dvc.yaml").read_text())
    serve = shlex.split(monitoring["stages"]["serve_samples"]["cmd"])
    assert params["dataset_id"] == 332
    assert params["target_transform"]["name"] == "log1p"
    assert params["monitoring"]["analysis_dataset"] == "api_predictions"
    assert serve[serve.index("--drop_columns") + 1] == "shares"
