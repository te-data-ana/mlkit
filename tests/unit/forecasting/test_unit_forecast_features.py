"""Test forecasting feature construction."""

import numpy as np
import pandas as pd
import pytest
from utilsforecast.feature_engineering import fourier

from mlkit.config.forecasting import ForecastFeatures, FourierSpec
from mlkit.forecasting.features import add_fourier_features
from mlkit.use_cases import ForecastingUseCase


def test_fourier_values_are_stable_across_windows_and_series(
    forecast_case: ForecastingUseCase,
) -> None:
    features = ForecastFeatures(fourier=[FourierSpec(season_length=12, k=2)])
    times = pd.date_range("1969-12-31 23:30", periods=20, freq="10min")
    frame = pd.concat(
        [pd.DataFrame({"zone": zone, "time": times}) for zone in ("a", "b")],
        ignore_index=True,
    )
    reference, _ = fourier(
        pd.DataFrame({"unique_id": "ref", "ds": np.arange(12)}),
        freq=1,
        season_length=12,
        k=2,
    )
    generated = add_fourier_features(
        df=frame, use_case=forecast_case, features=features
    )
    columns = list(features.fourier_feature_columns)
    steps = (
        times.astype("datetime64[ns]").astype("int64") // pd.Timedelta("10min").value
    )
    expected = reference[columns].to_numpy()[steps % 12]
    np.testing.assert_array_equal(
        generated.loc[generated.zone == "a", columns], expected
    )
    np.testing.assert_array_equal(
        generated.loc[generated.zone == "b", columns], expected
    )
    subset = frame.groupby("zone", sort=False).tail(8)
    pd.testing.assert_frame_equal(
        add_fourier_features(df=subset, use_case=forecast_case, features=features),
        generated.loc[subset.index],
    )
    earlier = frame.loc[frame.time < times[12]]
    later = frame.loc[frame.time >= times[12]]
    pd.testing.assert_frame_equal(
        pd.concat(
            [
                add_fourier_features(
                    df=earlier, use_case=forecast_case, features=features
                ),
                add_fourier_features(
                    df=later, use_case=forecast_case, features=features
                ),
            ]
        ).sort_index(),
        generated,
    )
    with pytest.raises(ValueError, match="collide"):
        add_fourier_features(df=generated, use_case=forecast_case, features=features)
