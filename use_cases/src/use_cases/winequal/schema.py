"""Input features for UCI Wine Quality."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Measurement = Annotated[float, Field(ge=0)]


class WinequalInputFeatures(BaseModel):
    """Physicochemical measurements and color of a wine sample."""

    model_config = ConfigDict(allow_inf_nan=False)

    fixed_acidity: Measurement
    volatile_acidity: Measurement
    citric_acid: Measurement
    residual_sugar: Measurement
    chlorides: Measurement
    free_sulfur_dioxide: Measurement
    total_sulfur_dioxide: Measurement
    density: Measurement
    p_h: Measurement
    sulphates: Measurement
    alcohol: Measurement
    color: Literal["red", "white"]
