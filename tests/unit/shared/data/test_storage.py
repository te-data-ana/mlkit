import pandas as pd
import pytest

from mlkit.data.storage import (
    _partition_filters,
)


@pytest.mark.unit
def test_partition_filters_include_every_month_in_range() -> None:
    assert _partition_filters(
        pd.Timestamp("2025-12-15"),
        pd.Timestamp("2026-02-01"),
    ) == [
        [("year", "==", 2025), ("month", "==", 12)],
        [("year", "==", 2026), ("month", "==", 1)],
        [("year", "==", 2026), ("month", "==", 2)],
    ]


@pytest.mark.unit
def test_partition_filters_reject_reversed_dates() -> None:
    with pytest.raises(ValueError, match="before or equal"):
        _partition_filters(pd.Timestamp("2026-02-01"), pd.Timestamp("2026-01-01"))
