"""Feature schema for UCI garment employee productivity."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Nonnegative = Annotated[float, Field(ge=0)]


class ProductivityInputFeatures(BaseModel):
    """Recorded production-team attributes for a working day."""

    model_config = ConfigDict(allow_inf_nan=False)

    # quarter: Literal["Quarter1", "Quarter2", "Quarter3", "Quarter4", "Quarter5"]
    department: Literal["sweing", "finishing"]
    day: Literal["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"]
    team: Annotated[int, Field(ge=1)]
    targeted_productivity: Nonnegative
    smv: Nonnegative
    wip: Nonnegative | None
    over_time: Nonnegative
    incentive: Nonnegative
    idle_time: Nonnegative
    idle_men: Nonnegative
    no_of_style_change: Nonnegative
    no_of_workers: Nonnegative
