"""Dynamic weather and calendar features for Seoul bike demand."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Nonnegative = Annotated[float, Field(ge=0)]
Indicator = Annotated[int, Field(ge=0, le=1)]


class BikeDemandDynamicFeatures(BaseModel):
    """Weather measurements and known calendar and operation indicators."""

    model_config = ConfigDict(allow_inf_nan=False)

    temperature: float
    humidity: Annotated[float, Field(ge=0, le=100)]
    wind_speed: Nonnegative
    visibility: Nonnegative
    dew_point_temperature: float
    solar_radiation: Nonnegative
    rainfall: Nonnegative
    snowfall: Nonnegative
    season_winter: Indicator
    season_spring: Indicator
    season_summer: Indicator
    season_autumn: Indicator
    holiday: Indicator
    functioning_day: Indicator

    @model_validator(mode="after")
    def validate_season(self) -> Self:
        """Require exactly one active season."""
        if (
            self.season_winter
            + self.season_spring
            + self.season_summer
            + self.season_autumn
            != 1
        ):
            raise ValueError("Exactly one season indicator must be active.")
        return self
