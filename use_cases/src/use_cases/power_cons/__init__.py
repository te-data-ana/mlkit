"""Day-ahead power consumption forecasting for three Tetouan City distribution zones."""

from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import LocalStandardScaler

from mlkit.use_cases import ForecastingUseCase

POWER_CONS_USE_CASE = ForecastingUseCase(
    name="power_cons",
    description="Forecast ten-minute power consumption for three distribution zones.",
    series_column="zone",
    time_column="date_time",
    target_column="power",
    horizon=144,
    min_history=1008,
    mlforecast_params={
        "freq": "10min",
        "lags": [1, 144, 1008],
        "date_features": ["hour", "minute", "dayofweek"],
        "lag_transforms": {1: [RollingMean(window_size=6)]},
        "target_transforms": [LocalStandardScaler()],
    },
)
