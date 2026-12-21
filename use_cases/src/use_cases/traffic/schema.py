"""Dynamic weather features for traffic forecasting."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class TrafficDynamicFeatures(BaseModel):
    """Temperature in Kelvin and cloud cover as a percentage."""

    model_config = ConfigDict(allow_inf_nan=False)

    temp: float
    clouds_all: Annotated[float, Field(ge=0, le=100)]
