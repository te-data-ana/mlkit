from dataclasses import dataclass, field
from datetime import date
from math import isfinite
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
from mlkit.config.seeds import resolve_seed, validate_seed


@dataclass(frozen=True)
class TuningConfig:
    enabled: bool = False
    n_trials: int = 50
    n_splits: int = 4
    metric: str = "roc_auc"

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("tuning.enabled must be a boolean.")
        if type(self.n_trials) is not int or self.n_trials < 1:
            raise ValueError("tuning.n_trials must be a positive integer.")
        if type(self.n_splits) is not int or self.n_splits < 2:
            raise ValueError("tuning.n_splits must be at least 2.")
        if self.metric not in {"roc_auc", "pr_auc", "mae"}:
            raise ValueError("tuning.metric must be roc_auc, pr_auc or mae.")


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
        """Require model randomness to be configured through seeds.model."""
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
        """Validate explicit component seeds."""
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
        """Accept unquoted YAML dates."""
        if isinstance(values, dict):
            return {
                key: value.isoformat() if isinstance(value, date) else value
                for key, value in values.items()
            }
        return values

    @model_validator(mode="after")
    def validate_range(self) -> "ForecastWindowConfig":
        """Require both bounds or neither, in chronological order."""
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
        """Accept positive job counts or -1 for all available CPUs."""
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
        """Check that the configured history covers explicit lags."""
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
        """Validate the root random seed."""
        return validate_seed(value)

    @field_validator("tuning", mode="before")
    @classmethod
    def parse_forecast_tuning(cls, value: Any) -> Any:
        """Apply forecasting defaults without coercing tuning fields."""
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
        """Restrict forecasting to supported objectives."""
        if value.metric != "mae":
            raise ValueError("Forecast tuning metric must be mae.")
        return value


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Controls LightGBM's inner-holdout early stopping."""

    enabled: bool = True
    stopping_rounds: int = 50

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("model.early_stopping.enabled must be a boolean.")
        if type(self.stopping_rounds) is not int or self.stopping_rounds < 1:
            raise ValueError(
                "model.early_stopping.stopping_rounds must be a positive integer."
            )


@dataclass
class ModelConfig:
    model_alias: str
    model_params: dict[str, Any]
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)

    def __post_init__(self) -> None:
        """Validate model configuration."""
        if not isinstance(self.model_alias, str) or not self.model_alias:
            raise ValueError("model_alias must be provided as a string.")
        if not isinstance(self.model_params, dict):
            raise TypeError("model_params must be a dictionary.")
        if not isinstance(self.early_stopping, EarlyStoppingConfig):
            raise TypeError("model.early_stopping must be an EarlyStoppingConfig.")


@dataclass
class PreprocessingConfig:
    numeric_impute_strategy: str = "median"
    categorical_impute_strategy: str = "most_frequent"

    def __post_init__(self) -> None:
        if self.numeric_impute_strategy not in {
            "mean",
            "median",
            "most_frequent",
            "constant",
        }:
            raise ValueError("Invalid numeric imputation strategy.")
        if self.categorical_impute_strategy not in {"most_frequent", "constant"}:
            raise ValueError("Invalid categorical imputation strategy.")


@dataclass(frozen=True)
class TargetTransformConfig:
    """Configuration for an optional regression target transformation."""

    name: str = "none"
    lower: float = 0.0
    upper: float = 1.0
    epsilon: float = 1e-6
    forward: str | None = None
    inverse: str | None = None

    def __post_init__(self) -> None:
        if self.name not in {"none", "log", "log1p", "logit", "custom"}:
            raise ValueError(
                "target_transform.name must be none, log, log1p, logit, or custom."
            )
        for name in ("lower", "upper", "epsilon"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError(f"target_transform.{name} must be a finite number.")
        if self.lower >= self.upper or not isfinite(self.upper - self.lower):
            raise ValueError("target_transform bounds must be finite and increasing.")
        if not 0 < self.epsilon < 0.001 or 1.0 - self.epsilon == 1.0:
            raise ValueError(
                "target_transform.epsilon must be between 0 and 0.001 and "
                "large enough to distinguish 1 - epsilon from 1."
            )
        if self.name == "custom":
            if not all(
                isinstance(path, str) and ":" in path and all(path.split(":", 1))
                for path in (self.forward, self.inverse)
            ):
                raise ValueError(
                    "Custom target transforms require module:function forward and inverse paths."
                )
        elif self.forward is not None or self.inverse is not None:
            raise ValueError(
                "Forward and inverse paths require a custom target transform."
            )


@dataclass(frozen=True)
class FeatureSelectionConfig:
    enabled: bool = False
    threshold: float = 0.0
    n_repeats: int = 5

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("feature_selection.enabled must be a boolean.")
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not isfinite(self.threshold)
        ):
            raise ValueError("feature_selection.threshold must be finite.")
        if type(self.n_repeats) is not int or self.n_repeats < 1:
            raise ValueError("feature_selection.n_repeats must be a positive integer.")


@dataclass(frozen=True)
class ShapConfig:
    max_background: int = 25
    max_samples: int = 25
    max_display: int = 10

    def __post_init__(self) -> None:
        for name in ("max_background", "max_samples", "max_display"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"shap.{name} must be a positive integer.")


@dataclass
class CalibrationConfig:
    method: str = "none"
    n_splits: int = 3
    n_bins: int = 10

    def __post_init__(self) -> None:
        """Validate calibration settings."""
        if self.method not in {"none", "sigmoid", "isotonic"}:
            raise ValueError("calibration.method must be none, sigmoid, or isotonic.")
        if type(self.n_splits) is not int or self.n_splits < 2:
            raise ValueError("calibration n_splits must be at least 2.")
        if type(self.n_bins) is not int or self.n_bins < 1:
            raise ValueError("calibration n_bins must be a positive integer.")


@dataclass
class PromotionConfig:
    enabled: bool = False
    min_delta: float = 0.005
    metric_weights: dict[str, float] = field(
        default_factory=lambda: {
            "roc_auc": 0.2,
            "pr_auc": 0.2,
            "f1": 0.2,
            "brier_score": 0.2,
            "calibration_error": 0.2,
        }
    )

    def __post_init__(self) -> None:
        """Validate promotion weights and the required promotion delta."""
        if type(self.enabled) is not bool:
            raise TypeError("promotion.enabled must be a boolean.")
        allowed_metrics = {
            "roc_auc",
            "pr_auc",
            "f1",
            "brier_score",
            "calibration_error",
            "mae",
        }
        if (
            not isinstance(self.metric_weights, dict)
            or not self.metric_weights
            or not set(self.metric_weights).issubset(allowed_metrics)
        ):
            raise ValueError(
                "metric_weights must include one or more supported evaluation "
                f"metrics: {', '.join(sorted(allowed_metrics))}."
            )
        if any(
            not isinstance(weight, float) or not isfinite(weight) or weight < 0
            for weight in self.metric_weights.values()
        ):
            raise ValueError("metric_weights must be finite and non-negative.")
        if "mae" in self.metric_weights and set(self.metric_weights) != {"mae"}:
            raise ValueError(
                "Regression MAE promotion cannot mix classification metrics."
            )
        if sum(self.metric_weights.values()) <= 0:
            raise ValueError("metric_weights must have a positive total weight.")
        if (
            not isinstance(self.min_delta, float)
            or not isfinite(self.min_delta)
            or self.min_delta < 0
        ):
            raise ValueError("min_delta must be finite and non-negative.")


@dataclass(frozen=True)
class TrainingSeedOverrides:
    """Optional independent seeds for training components."""

    training: int | None = None
    model: int | None = None

    def __post_init__(self) -> None:
        for seed in (self.training, self.model):
            if seed is not None:
                validate_seed(seed)


@dataclass(frozen=True)
class TrainingConfig:
    model: ModelConfig
    use_case: str = ""
    split_name: str = "default"
    random_state: int = 42
    n_jobs: int = 1
    register_model: bool = False
    seed_overrides: TrainingSeedOverrides = field(default_factory=TrainingSeedOverrides)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    target_transform: TargetTransformConfig = field(
        default_factory=TargetTransformConfig
    )
    tuning: TuningConfig = field(default_factory=TuningConfig)
    feature_selection: FeatureSelectionConfig = field(
        default_factory=FeatureSelectionConfig
    )
    shap: ShapConfig = field(default_factory=ShapConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    promotion: PromotionConfig = field(default_factory=PromotionConfig)

    def __post_init__(self) -> None:
        validate_seed(self.random_state)
        if not isinstance(self.use_case, str):
            raise TypeError("use_case must be a string.")
        if not isinstance(self.split_name, str) or not self.split_name:
            raise ValueError("split.name must be nonempty text.")
        if type(self.n_jobs) is not int or self.n_jobs == 0 or self.n_jobs < -1:
            raise ValueError("training.n_jobs must be a positive integer or -1.")
        if type(self.register_model) is not bool:
            raise TypeError("registration.enabled must be a boolean.")
        if "random_state" in self.model.model_params:
            raise ValueError(
                "Set model randomness using seeds.model, not model_params.random_state."
            )

    @property
    def training_seed(self) -> int:
        """Return the effective tuning and cross-validation seed."""
        return resolve_seed(self.random_state, self.seed_overrides.training)

    @property
    def model_seed(self) -> int:
        """Return the effective model seed."""
        return resolve_seed(self.random_state, self.seed_overrides.model)
