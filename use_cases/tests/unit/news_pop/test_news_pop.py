"""Tests for online news popularity."""

import pytest
from _case_support import (
    news_pop_record as _record,
)
from pydantic import ValidationError
from use_cases.news_pop import NewsPopInputFeatures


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
