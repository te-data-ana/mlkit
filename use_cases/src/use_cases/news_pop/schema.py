"""Feature schema for UCI Online News Popularity."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Nonnegative = Annotated[float, Field(ge=0)]
UnitInterval = Annotated[float, Field(ge=0, le=1)]
Polarity = Annotated[float, Field(ge=-1, le=1)]
NegativePolarity = Annotated[float, Field(ge=-1, le=0)]
Indicator = Literal[0, 1]


class NewsPopInputFeatures(BaseModel):
    """Article statistics and historical keyword and reference statistics."""

    model_config = ConfigDict(allow_inf_nan=False)

    timedelta: Nonnegative
    n_tokens_title: Nonnegative
    n_tokens_content: Nonnegative
    n_unique_tokens: Nonnegative
    n_non_stop_words: Nonnegative
    n_non_stop_unique_tokens: Nonnegative
    num_hrefs: Nonnegative
    num_self_hrefs: Nonnegative
    num_imgs: Nonnegative
    num_videos: Nonnegative
    average_token_length: Nonnegative
    num_keywords: Nonnegative
    data_channel_is_lifestyle: Indicator
    data_channel_is_entertainment: Indicator
    data_channel_is_bus: Indicator
    data_channel_is_socmed: Indicator
    data_channel_is_tech: Indicator
    data_channel_is_world: Indicator
    kw_min_min: float
    kw_max_min: Nonnegative
    kw_avg_min: float
    kw_min_max: Nonnegative
    kw_max_max: Nonnegative
    kw_avg_max: Nonnegative
    kw_min_avg: float
    kw_max_avg: Nonnegative
    kw_avg_avg: Nonnegative
    self_reference_min_shares: Nonnegative
    self_reference_max_shares: Nonnegative
    self_reference_avg_sharess: Nonnegative
    weekday_is_monday: Indicator
    weekday_is_tuesday: Indicator
    weekday_is_wednesday: Indicator
    weekday_is_thursday: Indicator
    weekday_is_friday: Indicator
    weekday_is_saturday: Indicator
    weekday_is_sunday: Indicator
    is_weekend: Indicator
    lda_00: UnitInterval
    lda_01: UnitInterval
    lda_02: UnitInterval
    lda_03: UnitInterval
    lda_04: UnitInterval
    global_subjectivity: UnitInterval
    global_sentiment_polarity: Polarity
    global_rate_positive_words: UnitInterval
    global_rate_negative_words: UnitInterval
    rate_positive_words: UnitInterval
    rate_negative_words: UnitInterval
    avg_positive_polarity: UnitInterval
    min_positive_polarity: UnitInterval
    max_positive_polarity: UnitInterval
    avg_negative_polarity: NegativePolarity
    min_negative_polarity: NegativePolarity
    max_negative_polarity: NegativePolarity
    title_subjectivity: UnitInterval
    title_sentiment_polarity: Polarity
    abs_title_subjectivity: UnitInterval
    abs_title_sentiment_polarity: UnitInterval
