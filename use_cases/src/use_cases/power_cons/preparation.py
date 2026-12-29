"""UCI power-consumption forecasting preparation."""

from mlkit.data.forecast_preparation import UCIForecastingPreparation

POWER_CONS_PREPARATION = UCIForecastingPreparation(
    use_case="power_cons",
    time_column="date_time",
    time_format="%m/%d/%Y %H:%M",
    target_series={
        "zone_1_power_consumption": "zone_1",
        "zone_2_power_consumption": "zone_2",
        "zone_3_power_consumption": "zone_3",
    },
    dynamic_features={"temperature": "temperature", "wind_speed": "wind_speed"},
)
