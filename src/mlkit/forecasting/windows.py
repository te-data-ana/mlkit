"""Calculate history requirements and positions for rolling forecast windows."""

from dataclasses import dataclass

from mlkit.config.forecasting import ForecastFeatures


@dataclass(frozen=True)
class FeatureHistory:
    """Observation count required to compute the configured forecast features.

    ``minimum`` is unknown when a data-dependent transform prevents a
    generally applicable result; ``lower_bound`` remains a known requirement.
    """

    minimum: int | None
    lower_bound: int
    unknown_reasons: tuple[str, ...] = ()


def feature_history(features: ForecastFeatures) -> FeatureHistory:
    """Calculate feature-history requirements for prediction.

    Counts describe finite feature availability, not whether a particular
    estimator or set of values can be fitted successfully.

    Args:
        features: Forecast feature and target-transform configuration.

    Returns:
        The feature-history minimum or a lower bound with reasons it is unknown.
    """
    _, effective = features.compile()
    differences = 0
    unknown = []
    for spec in effective["target_transforms"]:
        if spec["name"] == "Differences":
            differences += sum(spec["params"]["differences"])
        elif spec["name"] == "LocalBoxCox":
            unknown.append("LocalBoxCox has data-dependent fitting requirements")
        elif spec["name"] not in {
            "LocalStandardScaler",
            "LocalMinMaxScaler",
            "LocalRobustScaler",
        }:
            unknown.append(f"Unsupported target transform {spec['name']}")

    required = max([1, *effective["lags"]])
    for spec in effective["lag_transforms"]:
        name, lag, params = spec["name"], spec["lag"], spec["params"]
        if name.startswith(("Rolling", "SeasonalRolling")):
            samples = params["min_samples"]
            if samples is None:
                samples = params["window_size"]
            if name.endswith("Std"):
                samples = max(samples, 2)
                if params["window_size"] < 2:
                    unknown.append(f"{name} needs at least two window samples")
            spacing = params["season_length"] if name.startswith("Seasonal") else 1
            required = max(required, lag + spacing * (samples - 1))
        elif name == "ExpandingQuantile":
            required = max(required, lag)
        elif name.startswith("Expanding") or name == "ExponentiallyWeightedMean":
            required = max(required, lag + 1)
        else:
            required = max(required, lag)
            unknown.append(f"Unsupported lag transform {name}")

    lower_bound = differences + required
    return FeatureHistory(
        minimum=None if unknown else lower_bound,
        lower_bound=lower_bound,
        unknown_reasons=tuple(dict.fromkeys(unknown)),
    )


def validation_window_starts(
    length: int, horizon: int, num_windows: int, step_size: int
) -> list[int]:
    """Return end-anchored, zero-based starts, including negative positions.

    Args:
        length: Number of observations on the common time grid.
        horizon: Number of observations per window.
        num_windows: Number of windows.
        step_size: Distance between consecutive starts.

    Returns:
        Starts in chronological order.
    """
    if type(length) is not int or length < 0:
        raise ValueError("Grid length must be a non-negative integer.")
    if any(type(n) is not int or n < 1 for n in (horizon, num_windows, step_size)):
        raise ValueError("Horizon, windows and step size must be positive integers.")
    return [
        length - horizon - (num_windows - 1 - index) * step_size
        for index in range(num_windows)
    ]
