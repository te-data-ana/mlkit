"""Test the phishing classification use case."""

import pytest
from pydantic import ValidationError
from use_cases.phishing import PhishingInputFeatures


def test_schema_rejects_missing_or_invalid_features() -> None:
    record = {name: 0 for name in PhishingInputFeatures.model_fields}
    record["letter_ratio_in_url"] = 0.5
    assert PhishingInputFeatures(**record).letter_ratio_in_url == 0.5
    record["url_length"] = "not-a-number"
    with pytest.raises(ValidationError):
        PhishingInputFeatures(**record)
    record["url_length"] = 20
    record["is_https"] = 2
    with pytest.raises(ValidationError):
        PhishingInputFeatures(**record)
