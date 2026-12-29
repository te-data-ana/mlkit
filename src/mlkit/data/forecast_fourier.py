"""Generate timestamp-stable Fourier features for forecasting."""

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from utilsforecast.feature_engineering import fourier

from mlkit.config.forecasting import ForecastFeatures
from mlkit.use_cases import ForecastingUseCase


def add_fourier_features(
    df: pd.DataFrame, use_case: ForecastingUseCase, features: ForecastFeatures
) -> pd.DataFrame:
    """Append internally generated Fourier terms to timestamped rows.

    Args:
        df: Validated history or future rows with timestamps.
        use_case: Forecasting contract.
        features: Model feature configuration.

    Returns:
        A copy with generated columns in specification order.

    Raises:
        ValueError: If generated feature names overlap existing columns.
    """
    columns = features.fourier_feature_columns
    if set(df.columns).intersection(columns):
        raise ValueError("Fourier feature names collide with existing columns.")
    result = df.copy()
    if not columns:
        return result
    frequency_ns = to_offset(use_case.frequency).nanos
    timestamps = pd.to_datetime(result[use_case.time_column]).astype("datetime64[ns]")
    steps = timestamps.astype("int64").to_numpy() // frequency_ns
    for spec in features.fourier:
        reference = pd.DataFrame(
            {"unique_id": "reference", "ds": np.arange(spec.season_length)}
        )
        reference, _ = fourier(
            df=reference, freq=1, season_length=spec.season_length, k=spec.k
        )
        names = [
            f"{operation}{order}_{spec.season_length}"
            for operation in ("sin", "cos")
            for order in range(1, spec.k + 1)
        ]
        result[names] = reference[names].to_numpy()[steps % spec.season_length]
    return result
