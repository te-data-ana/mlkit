"""Weekly steel-industry energy consumption forecasting."""

from mlkit.use_cases import ForecastingUseCase, FourierSpec

ENERGY_USE_CASE = ForecastingUseCase(
    name="energy",
    description="Forecast 15-minute steel-industry electricity consumption.",
    series_column="industry",
    time_column="date_time",
    target_column="usage_kwh",
    frequency="15min",
    horizon=672,
    target_type="nonnegative_continuous",
    fourier=(FourierSpec(96, 3), FourierSpec(672, 3)),
)
