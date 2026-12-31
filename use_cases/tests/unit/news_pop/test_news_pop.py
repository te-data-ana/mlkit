"""Tests for online news popularity."""

import shlex
from pathlib import Path

import pytest
import yaml
from _case_support import (
    news_pop_record as _record,
)
from pydantic import ValidationError
from use_cases.news_pop import NewsPopInputFeatures

pytestmark = pytest.mark.usecase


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


@pytest.mark.unit
def test_news_pipeline_uses_api_sample_and_log_transform() -> None:
    directory = Path(__file__).resolve().parents[4] / "pipeline" / "news_pop"
    params = yaml.safe_load((directory / "params.yaml").read_text())
    monitoring = yaml.safe_load((directory / "monitoring/dvc.yaml").read_text())
    serve = shlex.split(monitoring["stages"]["serve_samples"]["cmd"])
    assert params["dataset_id"] == 332
    assert params["target_transform"]["name"] == "log1p"
    assert params["monitoring"]["analysis_dataset"] == "api_predictions"
    assert serve[serve.index("--drop_columns") + 1] == "shares"
