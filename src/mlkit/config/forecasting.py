"""Serializable configuration and construction of MLForecast features."""

import inspect
import itertools
import json
import math
from fractions import Fraction
from typing import Annotated, Any

from mlforecast import lag_transforms, target_transforms
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

PositiveInt = Annotated[StrictInt, Field(gt=0)]


class FourierSpec(BaseModel):
    """Configure a Fourier season length and harmonic order in observations."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    season_length: PositiveInt
    k: PositiveInt

    @model_validator(mode="after")
    def validate_spec(self) -> "FourierSpec":
        """Require enough observations for the configured harmonic order.

        Returns:
            The validated specification.

        Raises:
            ValueError: If twice the harmonic order is not below the season length.
        """
        if 2 * self.k >= self.season_length:
            raise ValueError(
                "Fourier requires positive integers and 2*k < season_length."
            )
        return self


LAG_TRANSFORMS = {
    name: getattr(lag_transforms, name)
    for name in (
        "RollingMean",
        "RollingStd",
        "RollingMin",
        "RollingMax",
        "RollingQuantile",
        "SeasonalRollingMean",
        "SeasonalRollingStd",
        "SeasonalRollingMin",
        "SeasonalRollingMax",
        "SeasonalRollingQuantile",
        "ExpandingMean",
        "ExpandingStd",
        "ExpandingMin",
        "ExpandingMax",
        "ExpandingQuantile",
        "ExponentiallyWeightedMean",
    )
}
TARGET_TRANSFORMS = {
    name: getattr(target_transforms, name)
    for name in (
        "Differences",
        "LocalStandardScaler",
        "LocalMinMaxScaler",
        "LocalRobustScaler",
        "LocalBoxCox",
    )
}


class LagTransformGroup(BaseModel):
    """Apply a transform to lags and a Cartesian grid of arguments."""

    model_config = ConfigDict(extra="forbid", strict=True)
    lags: list[PositiveInt] = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    grid: dict[str, list[Any]] = Field(default_factory=dict)


class TargetTransformSpec(BaseModel):
    """One ordered target transformation."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


class ForecastFeatures(BaseModel):
    """YAML-compatible forecast model features (excluding dataset frequency)."""

    model_config = ConfigDict(extra="forbid", strict=True)
    lags: list[PositiveInt] = Field(default_factory=list)
    date_features: list[str] = Field(default_factory=list)
    fourier: list[FourierSpec] = Field(default_factory=list)
    lag_transforms: dict[str, list[LagTransformGroup]] = Field(default_factory=dict)
    target_transforms: list[TargetTransformSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_features(self) -> "ForecastFeatures":
        """Check semantic constraints and constructor arguments.

        Returns:
            The validated feature configuration.

        Raises:
            ValueError: If features are duplicated, conflicting, or invalid.
        """
        if len(set(self.lags)) != len(self.lags):
            raise ValueError("lags must not contain duplicates.")
        if any(not feature.strip() for feature in self.date_features) or len(
            set(self.date_features)
        ) != len(self.date_features):
            raise ValueError("date_features must be nonempty and unique.")
        harmonics = [
            Fraction(order, spec.season_length)
            for spec in self.fourier
            for order in range(1, spec.k + 1)
        ]
        if len(set(harmonics)) != len(harmonics):
            raise ValueError("Fourier specifications contain duplicate harmonics.")
        if set(self.fourier_feature_columns).intersection(self.date_features):
            raise ValueError("Fourier feature names collide with date features.")
        self.compile()
        return self

    @property
    def fourier_feature_columns(self) -> tuple[str, ...]:
        """Return generated Fourier feature names in library order."""
        return tuple(
            f"{operation}{order}_{spec.season_length}"
            for spec in self.fourier
            for operation in ("sin", "cos")
            for order in range(1, spec.k + 1)
        )

    def compile(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Construct independent transforms and their serializable specification.

        Returns:
            A pair containing MLForecast constructor arguments and the expanded,
            JSON-compatible feature specification.

        Raises:
            ValueError: If transform definitions or their JSON values are invalid.
        """
        transforms: dict[int, list[Any]] = {}
        expanded: list[dict[str, Any]] = []
        seen: set[str] = set()
        for name, groups in self.lag_transforms.items():
            if name not in LAG_TRANSFORMS:
                raise ValueError(f"Unknown lag transform {name!r}.")
            if not groups:
                raise ValueError(f"lag_transforms.{name} must contain groups.")
            for index, group in enumerate(groups):
                path = f"lag_transforms.{name}[{index}]"
                if len(set(group.lags)) != len(group.lags):
                    raise ValueError(f"{path}.lags contains duplicates.")
                if set(group.params) & set(group.grid):
                    raise ValueError(f"{path} repeats parameters in params and grid.")
                if any(not values for values in group.grid.values()):
                    raise ValueError(f"{path}.grid values must be nonempty.")
                keys = list(group.grid)
                for values in itertools.product(*(group.grid[key] for key in keys)):
                    params = group.params | dict(zip(keys, values, strict=True))
                    for lag in group.lags:
                        transform = _construct(LAG_TRANSFORMS[name], params, path)
                        bound = inspect.signature(LAG_TRANSFORMS[name]).bind(**params)
                        bound.apply_defaults()
                        spec = {
                            "name": name,
                            "lag": lag,
                            "params": dict(bound.arguments),
                        }
                        try:
                            key = json.dumps(
                                spec,
                                sort_keys=True,
                                allow_nan=False,
                            )
                        except (TypeError, ValueError) as exc:
                            raise ValueError(
                                f"{path} must contain JSON values."
                            ) from exc
                        if key in seen:
                            raise ValueError(f"{path} produces a duplicate transform.")
                        seen.add(key)
                        transforms.setdefault(lag, []).append(transform)
                        expanded.append(spec)
        targets = []
        expanded_targets = []
        for index, spec in enumerate(self.target_transforms):
            path = f"target_transforms[{index}]"
            if spec.name not in TARGET_TRANSFORMS:
                raise ValueError(f"{path}: unknown target transform {spec.name!r}.")
            targets.append(_construct(TARGET_TRANSFORMS[spec.name], spec.params, path))
            bound = inspect.signature(TARGET_TRANSFORMS[spec.name]).bind(**spec.params)
            bound.apply_defaults()
            expanded_targets.append(
                {"name": spec.name, "params": dict(bound.arguments)}
            )
        effective = {
            "lags": list(self.lags),
            "date_features": list(self.date_features),
            "fourier": [
                {"season_length": spec.season_length, "k": spec.k}
                for spec in self.fourier
            ],
            "lag_transforms": expanded,
            "target_transforms": expanded_targets,
        }
        try:
            json.dumps(effective, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Forecast features must contain JSON values.") from exc
        return (
            {
                "lags": list(self.lags),
                "date_features": list(self.date_features),
                "lag_transforms": transforms,
                "target_transforms": targets,
            },
            effective,
        )

    def validate_history(self, min_history: int) -> None:
        """Check the minimum covers the explicitly configured lag offsets.

        Args:
            min_history: Number of historical observations available for features.

        Raises:
            ValueError: If the minimum does not cover a configured lag.
        """
        lags = self.lags + [
            lag
            for groups in self.lag_transforms.values()
            for group in groups
            for lag in group.lags
        ]
        if lags and min_history < max(lags):
            raise ValueError("Minimum forecast history must cover configured lags.")


def _construct(cls: type, params: dict[str, Any], path: str) -> Any:
    """Validate transform parameters and construct the requested transform.

    Args:
        cls: Transform class to instantiate.
        params: Constructor parameters from the feature configuration.
        path: Configuration path used in validation errors.

    Returns:
        Constructed transform instance.

    Raises:
        ValueError: If constructor parameters or their values are invalid.
    """
    try:
        inspect.signature(cls).bind(**params)
    except TypeError as exc:
        raise ValueError(f"{path}: invalid transform parameters: {exc}") from exc
    for name in ("window_size", "season_length", "min_samples"):
        value = params.get(name)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{path}.{name} must be a positive integer.")
    if "differences" in params and (
        not isinstance(params["differences"], list)
        or not params["differences"]
        or any(type(value) is not int or value < 1 for value in params["differences"])
    ):
        raise ValueError(f"{path}.differences must contain positive integers.")
    for name in ("p", "alpha"):
        if name in params:
            value = params[name]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
                or (name == "alpha" and value == 0)
            ):
                raise ValueError(f"{path}.{name} must be a valid probability.")
    if "scale" in params and params["scale"] not in ("iqr", "mad"):
        raise ValueError(f"{path}.scale must be 'iqr' or 'mad'.")
    if (
        params.get("min_samples") is not None
        and "window_size" in params
        and params["min_samples"] > params["window_size"]
    ):
        raise ValueError(f"{path}.min_samples exceeds window_size.")
    try:
        return cls(**params)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid transform parameters: {exc}") from exc
