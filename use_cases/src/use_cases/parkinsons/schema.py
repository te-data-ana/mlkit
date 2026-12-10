"""Feature schema for UCI Parkinson's Telemonitoring."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Nonnegative = Annotated[float, Field(ge=0)]


class ParkinsonsInputFeatures(BaseModel):
    """Demographics, time since recruitment, and biomedical voice measures."""

    model_config = ConfigDict(allow_inf_nan=False)

    age: Annotated[int, Field(ge=0)]
    test_time: float
    jitter_pct: Nonnegative
    jitterabs: Nonnegative
    jitter_rap: Nonnegative
    jitter_ppq5: Nonnegative
    jitter_ddp: Nonnegative
    shimmer: Nonnegative
    shimmerd_b: Nonnegative
    shimmer_apq3: Nonnegative
    shimmer_apq5: Nonnegative
    shimmer_apq11: Nonnegative
    shimmer_dda: Nonnegative
    nhr: Nonnegative
    hnr: float
    rpde: Nonnegative
    dfa: Nonnegative
    ppe: Nonnegative
    sex: Literal[0, 1]
