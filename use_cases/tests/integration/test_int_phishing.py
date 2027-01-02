"""Test integration behavior for the phishing classification use case."""

from pathlib import Path

import numpy as np
import pandas as pd
from use_cases.phishing import PHISHING_USE_CASE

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
