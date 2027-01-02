"""Test Optuna tuning utilities."""

import optuna
import pytest

from mlkit.models import MODEL_CATALOG, create_model
from mlkit.tuning.optuna import suggest_parameters


@pytest.mark.parametrize(
    "model_alias",
    [alias for alias in MODEL_CATALOG if alias not in {"dummy", "linreg"}],
)
def test_catalog_search_space_suggestions_build_each_model(
    model_alias: str,
) -> None:
    for task in ["classification", "regression"]:
        if task not in MODEL_CATALOG[model_alias]:
            continue
        if "search_space" not in MODEL_CATALOG[model_alias][task]:
            continue
        search_space = MODEL_CATALOG[model_alias][task]["search_space"]
        trial = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=7),
        ).ask()
        suggested = suggest_parameters(
            trial=trial,
            search_space=search_space,
        )
        model, _ = create_model(
            task=task,
            model_alias=model_alias,
            model_params=suggested,
        )
        assert model is not None
        assert set(suggested) == set(search_space)
