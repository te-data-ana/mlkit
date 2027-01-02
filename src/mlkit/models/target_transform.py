"""Regression target transformations for model pipelines."""

from importlib import import_module
from typing import Any, Self

import numpy as np
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin, is_regressor
from sklearn.compose import TransformedTargetRegressor

from mlkit.config.schemas import TargetTransformConfig


def _function(path: str) -> Any:
    """Resolve a custom transformation callable.

    Args:
        path: Callable path in ``module:name`` form.

    Returns:
        The imported callable.

    Raises:
        TypeError: If the resolved object is not callable.
    """
    module, name = path.split(":", 1)
    function = getattr(import_module(module), name)
    if not callable(function):
        raise TypeError(f"Target transform '{path}' must be callable.")
    return function


class TargetTransformer(TransformerMixin, BaseEstimator):
    """Transform a single target column and invert predictions."""

    def __init__(
        self,
        name: str,
        lower: float = 0.0,
        upper: float = 1.0,
        epsilon: float = 1e-6,
        forward: str | None = None,
        inverse: str | None = None,
    ) -> None:
        """Configure a target transformation.

        Args:
            name: Transformation name: log, log1p, logit, or custom.
            lower: Lower bound used by logit.
            upper: Upper bound used by logit.
            epsilon: Clipping margin used by logit.
            forward: Import path for a custom forward callable.
            inverse: Import path for a custom inverse callable.
        """
        self.name = name
        self.lower = lower
        self.upper = upper
        self.epsilon = epsilon
        self.forward = forward
        self.inverse = inverse

    def fit(self, X: Any, y: Any = None) -> Self:
        """Validate target values before fitting.

        Args:
            X: Single-column target values.
            y: Unused; accepted for scikit-learn compatibility.

        Returns:
            This transformer.
        """
        self.transform(X)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Transform finite target values.

        Args:
            X: Finite single-column target values.

        Returns:
            Transformed values with the same shape.

        Raises:
            ValueError: If values, transform configuration, or output are invalid.
        """
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != 1 or not np.isfinite(values).all():
            raise ValueError("Target values must be a finite single-column array.")
        if self.name == "log":
            if (values <= 0).any():
                raise ValueError("log target values must be strictly positive.")
            result = np.log(values)
        elif self.name == "log1p":
            if (values < 0).any():
                raise ValueError("log1p target values must be nonnegative.")
            result = np.log1p(values)
        elif self.name == "logit":
            if ((values < self.lower) | (values > self.upper)).any():
                raise ValueError(
                    "Logit target values must lie within the configured bounds."
                )
            normalized = (values - self.lower) / (self.upper - self.lower)
            result = logit(np.clip(normalized, self.epsilon, 1 - self.epsilon))
        elif self.name == "custom" and self.forward is not None:
            result = _function(self.forward)(values)
        else:
            raise ValueError(f"Unsupported target transform '{self.name}'.")
        return self._validate_output(values=result, shape=values.shape)

    def inverse_transform(self, X: Any) -> np.ndarray:
        """Invert predictions to the original target scale.

        Args:
            X: Transformed predictions.

        Returns:
            Finite predictions on the original scale, with the same shape.

        Raises:
            ValueError: If the transform or its output is invalid.
        """
        values = np.asarray(X, dtype=float)
        if self.name == "log":
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                result = np.exp(values)
            if not np.isfinite(result).all() or (result <= 0).any():
                raise ValueError(
                    "Log inverse predictions must be finite and strictly positive."
                )
        elif self.name == "log1p":
            result = np.expm1(values)
        elif self.name == "logit":
            result = self.lower + (self.upper - self.lower) * expit(values)
        elif self.name == "custom" and self.inverse is not None:
            result = _function(self.inverse)(values)
        else:
            raise ValueError(f"Unsupported target transform '{self.name}'.")
        return self._validate_output(values=result, shape=values.shape)

    @staticmethod
    def _validate_output(values: Any, shape: tuple[int, ...]) -> np.ndarray:
        """Require finite transformed values with the expected shape.

        Args:
            values: Values produced by a transform.
            shape: Expected output shape.

        Returns:
            Validated floating-point array.

        Raises:
            ValueError: If the output is nonfinite or changes shape.
        """
        result = np.asarray(values, dtype=float)
        if result.shape != shape or not np.isfinite(result).all():
            raise ValueError(
                "Target transform must return finite values with unchanged shape."
            )
        return result


def wrap_target_transform(
    model: BaseEstimator, config: TargetTransformConfig
) -> BaseEstimator:
    """Wrap a regressor while preserving the original estimator when disabled.

    Args:
        model: Estimator to wrap when target transformation is enabled.
        config: Transformation name and parameters.

    Returns:
        The original estimator if disabled, otherwise a transformed-target regressor.

    Raises:
        ValueError: If transformation is enabled for a non-regressor.
    """
    if config.name == "none":
        return model
    if not is_regressor(model):
        raise ValueError("Target transformations are only supported for regression.")
    transformer = TargetTransformer(
        name=config.name,
        lower=config.lower,
        upper=config.upper,
        epsilon=config.epsilon,
        forward=config.forward,
        inverse=config.inverse,
    )
    return TransformedTargetRegressor(
        regressor=model,
        transformer=transformer,
        check_inverse=config.name != "logit",
    )
