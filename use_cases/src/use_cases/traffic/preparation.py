"""UCI traffic forecasting preparation."""

from mlkit.data.forecast_preparation import UCIForecastingPreparation

TRAFFIC_PREPARATION = UCIForecastingPreparation(
    use_case="traffic",
    time_column="date_time",
    time_format="%Y-%m-%d %H:%M:%S",
    target_series={"traffic_volume": "i94_westbound_301"},
    dynamic_features={"temp": "temp", "clouds_all": "clouds_all"},
    duplicates="aggregate",
    feature_aggregation={"temp": "mean", "clouds_all": "mean"},
)
