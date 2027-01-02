"""Parameter sampling helpers for Optuna studies."""

from typing import Any

import optuna


def suggest_parameters(
    trial: optuna.Trial,
    search_space: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Sample one catalog-defined parameter set for an Optuna trial.

    Args:
        trial: Optuna trial used to suggest parameter values.
        search_space: Parameter names mapped to their type and sampling
            definitions, including bounds or categorical choices.

    Returns:
        Mapping of parameter names to sampled values.

    Raises:
        ValueError: If a parameter has an unsupported search-space type.
    """
    suggestions: dict[str, Any] = {}
    for name, definition in search_space.items():
        kind = definition["type"]
        if kind == "int":
            suggestions[name] = trial.suggest_int(
                name,
                definition["low"],
                definition["high"],
                step=definition.get("step", 1),
                log=definition.get("log", False),
            )
        elif kind == "float":
            suggestions[name] = trial.suggest_float(
                name,
                definition["low"],
                definition["high"],
                step=definition.get("step"),
                log=definition.get("log", False),
            )
        elif kind == "categorical":
            suggestions[name] = trial.suggest_categorical(
                name,
                definition["choices"],
            )
        else:
            raise ValueError(
                f"Unsupported search-space type '{kind}' for parameter '{name}'."
            )
    return suggestions
