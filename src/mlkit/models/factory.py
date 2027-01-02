"""Construct configured estimators from the model catalog."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from sklearn.base import BaseEstimator

from mlkit.models.catalog import MODEL_CATALOG

__all__ = ["create_model"]

logger = logging.getLogger(__name__)


def create_model(
    task: str,
    model_alias: str,
    *,
    model_params: Mapping[str, Any] | None,
    random_state: int | None = None,
    n_jobs: int | None = None,
) -> tuple[BaseEstimator, dict[str, Any]]:
    """Create a catalogued estimator with merged default/model parameters.

    Args:
        task: "classification" or "regression".
        model_alias: Key identifying the model family in ``MODEL_CATALOG``.
        model_params: Parameter overrides applied on top of catalog defaults.
        random_state: Optional seed for estimators that support it.
        n_jobs: Optional job-count override for estimators that support it.
        task: Classification or regression.

    Returns:
        Tuple containing the configured estimator and its effective model
        configuration dictionary.

    Raises:
        ValueError: If the task or model alias is unknown or incompatible.
    """

    try:
        if task not in {"classification", "regression"}:
            raise ValueError(f"Unknown model task '{task}'.")
        if model_alias not in MODEL_CATALOG:
            raise ValueError(
                f"Unknown model alias '{model_alias}'. "
                f"Must be one of {list(MODEL_CATALOG.keys())}."
            )
        if task not in MODEL_CATALOG[model_alias]:
            raise ValueError(f"Model '{model_alias}' does not support task '{task}'.")
        catalog_entry = MODEL_CATALOG[model_alias][task]
        merged_params = catalog_entry["default_params"] | (model_params or {})
        model = catalog_entry["estimator"](**merged_params)
        if random_state is not None and "random_state" in model.get_params(deep=False):
            model.set_params(random_state=random_state)
            merged_params["random_state"] = random_state
        if n_jobs is not None and catalog_entry.get("supports_n_jobs", False):
            model.set_params(n_jobs=n_jobs)
            merged_params["n_jobs"] = n_jobs
        logger.info(
            "Creating model '%s' with effective params: %s",
            model_alias,
            merged_params,
        )
        model_name = catalog_entry["estimator"].__name__

        model_config = {
            "model_alias": model_alias,
            "model_name": model_name,
            **merged_params,
        }

        return model, model_config
    except Exception:
        logger.exception("Failed to create model for alias '%s'.", model_alias)
        raise
