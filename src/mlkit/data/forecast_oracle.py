"""Generate evaluation-only future covariates from observed forecast history."""

import argparse
import logging
from pathlib import Path

import pandas as pd
from pandas.tseries.frequencies import to_offset

from mlkit.config.settings import RuntimeSettings
from mlkit.data.forecasting import read_forecast_history
from mlkit.use_cases import ForecastingUseCase, get_forecasting_use_case

logger = logging.getLogger(__name__)


def prepare_oracle_future(
    dataset_name: str,
    output_path: Path,
    cutoff: str,
    *,
    use_case: ForecastingUseCase,
    settings: RuntimeSettings | None = None,
) -> None:
    """Write observed future features as an evaluation-only oracle proxy.

    Args:
        dataset_name: Prepared forecasting dataset.
        output_path: Destination Parquet file.
        cutoff: Last observed timestamp for the forecast.
        use_case: Forecasting contract.
        settings: Optional data-directory settings.

    Raises:
        ValueError: If the cutoff or future covariates are invalid.
    """
    if not use_case.dynamic_feature_columns:
        raise ValueError("An oracle is not needed without dynamic features.")
    cutoff_time = pd.Timestamp(cutoff)
    if pd.isna(cutoff_time) or cutoff_time.tz is not None:
        raise ValueError("Forecast cutoff must be a timezone-naive timestamp.")
    frequency = pd.Timedelta(to_offset(use_case.frequency).nanos, unit="ns")
    if (cutoff_time - pd.Timestamp("1970-01-01")) % frequency:
        raise ValueError("Forecast cutoff must align to the forecast frequency.")
    df = read_forecast_history(
        dataset_name=dataset_name,
        use_case=use_case,
        settings=settings,
    )
    series_col = use_case.series_column
    time_col = use_case.time_column
    series_ids = tuple(sorted(df[series_col].unique()))
    cutoff_ids = set(df.loc[df[time_col] == cutoff_time, series_col])
    if cutoff_ids != set(series_ids):
        raise ValueError("Forecast cutoff must occur for every prepared series.")
    end = cutoff_time + frequency * use_case.horizon
    future = df.loc[
        df[time_col].gt(cutoff_time) & df[time_col].le(end),
        [series_col, time_col, *use_case.dynamic_feature_columns],
    ]
    future = use_case.validate_future(future, series_ids=series_ids, cutoff=cutoff_time)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    future.to_parquet(output_path, index=False)
    logger.info("Wrote observed-feature oracle proxy to '%s'.", output_path)


def main() -> None:
    """Write an evaluation-only oracle for a registered forecasting use case."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-case", required=True, help="Use case name.")
    parser.add_argument(
        "--dataset-name", required=True, help="Name of prepared forecasting dataset."
    )
    parser.add_argument(
        "--future",
        type=Path,
        required=True,
        help="Path to destination Parquet file containing future features.",
    )
    parser.add_argument(
        "--cutoff", required=True, help="Last observed timestamp for the forecast."
    )
    args = parser.parse_args()
    prepare_oracle_future(
        dataset_name=args.dataset_name,
        output_path=args.future,
        cutoff=args.cutoff,
        use_case=get_forecasting_use_case(args.use_case),
    )


if __name__ == "__main__":
    main()
