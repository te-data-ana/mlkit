"""Configuration schemas for forecast preparation, training, and prediction."""

from datetime import date
from typing import Any, Literal

import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from mlkit.config.forecasting import ForecastFeatures, PositiveInt
from mlkit.config.seeds import validate_seed
from mlkit.config.tuning import TuningConfig


class ForecastEarlyStoppingConfig(BaseModel):
    """Controls LightGBM iteration selection for forecast training."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: StrictBool = True
    n_windows: PositiveInt = 2
    eval_every: PositiveInt = 10
    early_stopping_evals: PositiveInt = 2
    early_stopping_pct: float = Field(
        default=0.01, ge=0, allow_inf_nan=False, strict=True
    )


class ForecastModelConfig(BaseModel):
    """Forecast estimator configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model_alias: str = Field(min_length=1)
    model_params: dict[str, Any] = Field(default_factory=dict)
    early_stopping: ForecastEarlyStoppingConfig = Field(
        default_factory=ForecastEarlyStoppingConfig
    )

    @field_validator("model_params")
    @classmethod
    def validate_model_seed(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Require model randomness to be configured through seeds.model.

        Args:
            value: Model estimator parameters.

        Returns:
            The validated parameter mapping.

        Raises:
            ValueError: If random_state is specified among model parameters.
        """
        if "random_state" in value:
            raise ValueError(
                "Set model randomness using seeds.model, not model_params.random_state."
            )
        return value


class ForecastSeedOverrides(BaseModel):
    """Optional independent forecast training and model seeds."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    training: StrictInt | Literal["inherit"] = "inherit"
    model: StrictInt | Literal["inherit"] = "inherit"

    @field_validator("training", "model")
    @classmethod
    def validate_component_seed(
        cls, value: int | Literal["inherit"]
    ) -> int | Literal["inherit"]:
        """Validate explicit component seeds.

        Args:
            value: Integer component seed or ``inherit``.

        Returns:
            The validated seed or ``inherit``.

        Raises:
            ValueError: If an integer seed is out of range.
        """
        return value if value == "inherit" else validate_seed(value)


class ForecastWindowConfig(BaseModel):
    """Optional inclusive time range of the prepared data to read.

    A date-only ``end`` includes the entire day.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    start: str | None = None
    end: str | None = None

    @model_validator(mode="before")
    @classmethod
    def stringify_dates(cls, values: Any) -> Any:
        """Accept unquoted YAML dates.

        Args:
            values: Raw model input, potentially containing date objects.

        Returns:
            A mapping with dates converted to ISO strings, or the input unchanged.
        """
        if isinstance(values, dict):
            return {
                key: value.isoformat() if isinstance(value, date) else value
                for key, value in values.items()
            }
        return values

    @model_validator(mode="after")
    def validate_range(self) -> "ForecastWindowConfig":
        """Require both bounds or neither, in chronological order.

        Returns:
            The validated window configuration.

        Raises:
            ValueError: If the bounds are incomplete, invalid, or reversed.
        """
        if (self.start is None) != (self.end is None):
            raise ValueError("'start' and 'end' must be provided together.")
        if self.start is not None and self.end is not None:
            try:
                start, end = pd.Timestamp(self.start), pd.Timestamp(self.end)
            except ValueError as exc:
                raise ValueError("'start' and 'end' must be valid dates.") from exc
            if start > end:
                raise ValueError("'start' must be before or equal to 'end'.")
        return self


class ForecastTrainingConfig(ForecastWindowConfig):
    """Forecast training execution settings and data window."""

    n_jobs: StrictInt = 1

    @field_validator("n_jobs")
    @classmethod
    def validate_n_jobs(cls, value: int) -> int:
        """Accept positive job counts or -1 for all available CPUs.

        Args:
            value: Requested worker count.

        Returns:
            The validated worker count.

        Raises:
            ValueError: If the count is zero or less than -1.
        """
        if value == 0 or value < -1:
            raise ValueError("training.n_jobs must be a positive integer or -1.")
        return value


class ForecastRegistrationConfig(BaseModel):
    """Forecast model registration settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: bool = False


class ForecastPreparationConfig(BaseModel):
    """Optional forecast snapshot preparation settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_target_gap: PositiveInt | None = None


class ForecastSettings(BaseModel):
    """Forecast history, features and rolling evaluation settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    min_history: PositiveInt
    season_length: PositiveInt
    num_validation_windows: PositiveInt = 3
    step_size: PositiveInt | None = None
    refit_every: PositiveInt | None = 1
    features: ForecastFeatures

    @model_validator(mode="after")
    def validate_history(self) -> "ForecastSettings":
        """Check that the configured history covers explicit lags.

        Returns:
            The validated forecast settings.

        Raises:
            ValueError: If the configured history does not cover the lags.
        """
        self.features.validate_history(self.min_history)
        return self


class ForecastConfig(BaseModel):
    """Configuration for a forecast training job."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    use_case: str = Field(min_length=1)
    dataset_id: PositiveInt | None = None
    random_state: StrictInt = 42
    seeds: ForecastSeedOverrides = Field(default_factory=ForecastSeedOverrides)
    model: ForecastModelConfig
    preparation: ForecastPreparationConfig = Field(
        default_factory=ForecastPreparationConfig
    )
    training: ForecastTrainingConfig = Field(default_factory=ForecastTrainingConfig)
    prediction: ForecastWindowConfig = Field(default_factory=ForecastWindowConfig)
    registration: ForecastRegistrationConfig = Field(
        default_factory=ForecastRegistrationConfig
    )
    forecast: ForecastSettings
    tuning: TuningConfig = Field(default_factory=lambda: TuningConfig(metric="mae"))

    @field_validator("random_state")
    @classmethod
    def validate_random_state(cls, value: int) -> int:
        """Validate the root random seed.

        Args:
            value: Root random seed.

        Returns:
            The validated seed.

        Raises:
            ValueError: If the seed is out of range.
        """
        return validate_seed(value)

    @field_validator("tuning", mode="before")
    @classmethod
    def parse_forecast_tuning(cls, value: Any) -> Any:
        """Apply forecasting defaults without coercing tuning fields.

        Args:
            value: Raw tuning configuration or an existing value.

        Returns:
            A tuning configuration for mappings, otherwise the unchanged value.

        Raises:
            ValueError: If the tuning configuration has invalid fields.
        """
        if isinstance(value, dict):
            try:
                return TuningConfig(**({"metric": "mae"} | value))
            except TypeError as exc:
                raise ValueError(
                    f"Invalid forecast tuning configuration: {exc}"
                ) from exc
        return value

    @field_validator("tuning")
    @classmethod
    def validate_forecast_tuning(cls, value: TuningConfig) -> TuningConfig:
        """Restrict forecasting to supported objectives.

        Args:
            value: Validated tuning configuration.

        Returns:
            The tuning configuration.

        Raises:
            ValueError: If the configured metric is not MAE.
        """
        if value.metric != "mae":
            raise ValueError("Forecast tuning metric must be mae.")
        return value
