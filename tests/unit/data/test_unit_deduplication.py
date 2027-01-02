"""Test data deduplication behavior."""

import pandas as pd
import pytest

from mlkit.data.deduplication import deduplicate_prepared_data


def test_deduplicate_prepared_data_uses_source_rows_and_positions() -> None:
    source = pd.DataFrame(
        {"value": [1, 1, 1, 1, None, None], "label": [0, 0, 1, 0, 0, 0]},
        index=[4, 4, 4, 7, 7, 9],
    )
    prepared = pd.DataFrame(
        {
            "value": [
                "first",
                "duplicate",
                "other target",
                "duplicate",
                "missing",
                "dup",
            ]
        },
        index=source.index,
    )
    result = deduplicate_prepared_data(source, prepared)
    assert result["value"].tolist() == ["first", "other target", "missing"]
    assert result.index.tolist() == [4, 4, 7]
    assert len(source) == len(prepared) == 6
    with pytest.raises(ValueError, match="same row count"):
        deduplicate_prepared_data(source, prepared.iloc[:-1])
