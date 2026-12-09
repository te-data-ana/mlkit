"""Input features for UCI Bike Sharing hourly rentals."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

NormalizedWeather = Annotated[float, Field(ge=0, le=1)]


class BikerentInputFeatures(BaseModel):
    """Calendar and normalized weather observations for one rental hour."""

    model_config = ConfigDict(allow_inf_nan=False)

    season: Literal[1, 2, 3, 4]
    mnth: Annotated[int, Field(ge=1, le=12)]
    hr: Annotated[int, Field(ge=0, le=23)]
    holiday: Literal[0, 1]
    weekday: Annotated[int, Field(ge=0, le=6)]
    workingday: Literal[0, 1]
    weathersit: Literal[1, 2, 3, 4]
    temp: NormalizedWeather
    atemp: NormalizedWeather
    hum: NormalizedWeather
    windspeed: NormalizedWeather
