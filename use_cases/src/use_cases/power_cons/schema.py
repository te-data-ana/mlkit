"""Dynamic weather features for power-consumption forecasting."""

from pydantic import BaseModel, ConfigDict


class PowerConsumptionDynamicFeatures(BaseModel):
    """Temperature and wind speed as provided by the source."""

    model_config = ConfigDict(allow_inf_nan=False)

    temperature: float
    wind_speed: float
