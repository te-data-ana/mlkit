from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from use_cases.phishing import PHISHING_USE_CASE, PhishingInputFeatures

from mlkit.data.uci import prepare_uci_snapshot


def _features(rows: int) -> pd.DataFrame:
    names = [
        "URLLength",
        "DomainLength",
        "IsDomainIP",
        "TLDLength",
        "NoOfSubDomain",
        "HasObfuscation",
        "NoOfObfuscatedChar",
        "ObfuscationRatio",
        "NoOfLettersInURL",
        "LetterRatioInURL",
        "NoOfDegitsInURL",
        "DegitRatioInURL",
        "NoOfEqualsInURL",
        "NoOfQMarkInURL",
        "NoOfAmpersandInURL",
        "NoOfOtherSpecialCharsInURL",
        "SpacialCharRatioInURL",
        "IsHTTPS",
        "LineOfCode",
        "LargestLineLength",
        "HasTitle",
        "DomainTitleMatchScore",
        "HasFavicon",
        "Robots",
        "IsResponsive",
        "NoOfURLRedirect",
        "NoOfSelfRedirect",
        "HasDescription",
        "NoOfPopup",
        "NoOfiFrame",
        "HasExternalFormSubmit",
        "HasSocialNet",
        "HasSubmitButton",
        "HasHiddenFields",
        "HasPasswordField",
        "Bank",
        "Pay",
        "Crypto",
        "HasCopyrightInfo",
        "NoOfImage",
        "NoOfCSS",
        "NoOfJS",
        "NoOfSelfRef",
        "NoOfEmptyRef",
        "NoOfExternalRef",
    ]
    data = {name: np.zeros(rows) for name in names}
    data["URL"] = ["https://example.invalid"] * rows
    data["LetterRatioInURL"] = np.full(rows, 0.75)
    return pd.DataFrame(data)


@pytest.mark.usecase
@pytest.mark.integration
def test_snapshot_normalizes_numeric_features_and_inverts_target(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _features(4).to_parquet(snapshot / "features.parquet")
    pd.DataFrame({"label": [0, 1, 0, 1]}).to_parquet(snapshot / "targets.parquet")
    output = tmp_path / "prepared.parquet"
    prepare_uci_snapshot(
        snapshot,
        output,
        target_mappings={"label": {0: 1, 1: 0}},
        use_case=PHISHING_USE_CASE,
    )
    result = pd.read_parquet(output)
    assert result["label"].tolist() == [1, 0, 1, 0]
    assert result["letter_ratio_in_url"].tolist() == [0.75] * 4
    assert "url" not in result
    assert list(result.drop(columns="label")) == list(PHISHING_USE_CASE.feature_columns)


@pytest.mark.usecase
@pytest.mark.unit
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


@pytest.mark.usecase
@pytest.mark.integration
def test_snapshot_rejects_invalid_target(tmp_path: Path) -> None:
    _features(2).to_parquet(tmp_path / "features.parquet")
    pd.DataFrame({"label": [0, 2]}).to_parquet(tmp_path / "targets.parquet")
    with pytest.raises(ValueError, match="unmapped"):
        prepare_uci_snapshot(
            tmp_path,
            tmp_path / "output.parquet",
            target_mappings={"label": {0: 1, 1: 0}},
            use_case=PHISHING_USE_CASE,
        )


@pytest.mark.usecase
@pytest.mark.integration
def test_snapshot_rejects_target_as_feature(tmp_path: Path) -> None:
    _features(2).assign(label=[0, 1]).to_parquet(tmp_path / "features.parquet")
    pd.DataFrame({"label": [0, 1]}).to_parquet(tmp_path / "targets.parquet")
    with pytest.raises(ValueError, match="must not overlap"):
        prepare_uci_snapshot(
            tmp_path, tmp_path / "output.parquet", use_case=PHISHING_USE_CASE
        )
