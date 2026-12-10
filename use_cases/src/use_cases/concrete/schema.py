"""Input features for UCI Concrete Compressive Strength."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Quantity = Annotated[float, Field(ge=0)]
Age = Annotated[int, Field(ge=1)]


class ConcreteInputFeatures(BaseModel):
    """Mixture component quantities in kg/m³ and concrete age in days."""

    model_config = ConfigDict(allow_inf_nan=False)

    cement: Quantity
    blast_furnace_slag: Quantity
    fly_ash: Quantity
    water: Quantity
    superplasticizer: Quantity
    coarse_aggregate: Quantity
    fine_aggregate: Quantity
    age: Age
