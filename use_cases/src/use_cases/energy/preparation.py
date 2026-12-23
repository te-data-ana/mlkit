"""UCI steel-industry energy consumption preparation."""

from mlkit.data.forecast_preparation import UCIForecastingPreparation

ENERGY_PREPARATION = UCIForecastingPreparation(
    use_case="energy",
    time_column="date",
    time_format="%d/%m/%Y %H:%M",
    target_series={"usage_k_wh": "steel_industry"},
    include_other=("date",),
    target_source="features",
)
