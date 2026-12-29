"""Weekly Seoul bike rental demand forecasting."""

from mlkit.use_cases import ForecastingUseCase

from .schema import BikeDemandDynamicFeatures

B_DEMAND_USE_CASE = ForecastingUseCase(
    name="b_demand",
    description="Forecast hourly Seoul bike rental demand.",
    series_column="location",
    time_column="date_time",
    target_column="rented_bike_count",
    frequency="h",
    horizon=168,
    dynamic_features=BikeDemandDynamicFeatures,
    target_type="count",
)
