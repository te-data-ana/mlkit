"""Day-ahead power consumption forecasting for three Tetouan City distribution zones."""

from mlforecast.lag_transforms import (
    RollingMean,
    SeasonalRollingMean,
)
from mlforecast.target_transforms import Differences, LocalStandardScaler

from mlkit.use_cases import ForecastingUseCase

POWER_CONS_USE_CASE = ForecastingUseCase(
    name="power_cons",
    description="Forecast ten-minute power consumption for three distribution zones.",
    series_column="zone",
    time_column="date_time",
    target_column="power",
    horizon=144,
    min_history=2016,
    mlforecast_params={
        "freq": "10min",
        "lags": [1, 6, 144, 288, 1008],
        "date_features": ["hour", "dayofweek"],
        "lag_transforms": {
            1: [
                RollingMean(window_size=6),
                RollingMean(window_size=144),
                RollingMean(window_size=1008),
                SeasonalRollingMean(season_length=144, window_size=6),
            ],
            144: [
                RollingMean(window_size=6),
                RollingMean(window_size=144),
            ],
            288: [RollingMean(window_size=144)],
        },
        "target_transforms": [Differences([1008]), LocalStandardScaler()],
    },
)
