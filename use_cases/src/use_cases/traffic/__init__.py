"""Hourly traffic-volume forecasting for westbound I-94."""

from mlkit.use_cases import ForecastingUseCase, FourierSpec

from .schema import TrafficDynamicFeatures

TRAFFIC_USE_CASE = ForecastingUseCase(
    name="traffic",
    description="Forecast hourly westbound I-94 traffic volume.",
    series_column="station",
    time_column="date_time",
    target_column="traffic_volume",
    frequency="h",
    horizon=168,
    dynamic_features=TrafficDynamicFeatures,
    target_type="count",
    fourier=(FourierSpec(24, 3), FourierSpec(168, 3)),
)
