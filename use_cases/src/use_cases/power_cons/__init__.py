"""Day-ahead power consumption forecasting for three Tetouan City distribution zones."""

from mlkit.use_cases import ForecastingUseCase, FourierSpec

from .schema import PowerConsumptionDynamicFeatures

POWER_CONS_USE_CASE = ForecastingUseCase(
    name="power_cons",
    description="Forecast ten-minute power consumption for three distribution zones.",
    series_column="zone",
    time_column="date_time",
    target_column="power",
    frequency="10min",
    horizon=144,
    dynamic_features=PowerConsumptionDynamicFeatures,
    fourier=(FourierSpec(144, 3), FourierSpec(1008, 3)),
)
