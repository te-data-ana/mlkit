"""Read prepared forecasting history from a partitioned Parquet dataset."""

import pandas as pd

from mlkit.config.settings import RuntimeSettings
from mlkit.data.storage import read_parquet_dataset
from mlkit.use_cases import ForecastingUseCase

PARTITION_COLUMNS = ["year", "month"]


def read_forecast_history(
    dataset_name: str,
    use_case: ForecastingUseCase,
    *,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    settings: RuntimeSettings | None = None,
) -> pd.DataFrame:
    """Read forecasting history for an optional inclusive time range.

    Args:
        dataset_name: Name of the month-partitioned dataset.
        use_case: Forecasting contract providing the series and time columns.
        start: Inclusive start; requires ``end``.
        end: Inclusive end; a date-only string includes the whole day.
        settings: Runtime snapshot used to locate the dataset.

    Returns:
        History sorted by series and time without partition columns.

    Raises:
        ValueError: If the selected range contains no rows.
    """
    df = read_parquet_dataset(
        dataset_name=dataset_name,
        timestamp_column=use_case.time_column,
        start=start,
        end=end,
        settings=settings,
    )
    if df.empty:
        raise ValueError(
            f"Dataset '{dataset_name}' has no rows in the requested time range."
        )
    return (
        df.drop(columns=PARTITION_COLUMNS)
        .sort_values([use_case.series_column, use_case.time_column])
        .reset_index(drop=True)
    )
