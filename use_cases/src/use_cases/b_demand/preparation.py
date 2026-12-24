"""UCI Seoul bike rental forecasting preparation."""

from mlkit.data.forecast_preparation import UCIForecastingPreparation

B_DEMAND_PREPARATION = UCIForecastingPreparation(
    use_case="b_demand",
    time_column="date",
    time_format="%d/%m/%Y",
    hour_column="hour",
    target_series={"rented_bike_count": "seoul_bikes"},
    target_source="features",
    dynamic_features={
        "temperature": "temperature",
        "humidity": "humidity",
        "wind_speed": "wind_speed",
        "visibility": "visibility",
        "dew_point_temperature": "dew_point_temperature",
        "solar_radiation": "solar_radiation",
        "rainfall": "rainfall",
        "snowfall": "snowfall",
    },
    target_feature_columns=("functioning_day",),
    categorical_features={
        "seasons": {
            "Winter": "season_winter",
            "Spring": "season_spring",
            "Summer": "season_summer",
            "Autumn": "season_autumn",
        },
        "holiday": {"Holiday": "holiday", "No Holiday": None},
        "functioning_day": {"Yes": "functioning_day", "No": None},
    },
)
