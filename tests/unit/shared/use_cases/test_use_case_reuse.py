from dataclasses import replace

import pandas as pd
import pytest
from pydantic import create_model

from mlkit.models import IdentityFeatureBuilder
from mlkit.use_cases import ClassTargetValues, ContinuousTargetValues, UseCase
from mlkit.use_cases.registry import get_use_case
from tests.support.integration_cases import (
    USE_CASE_REUSE_ALTERNATE_USE_CASE as ALTERNATE_USE_CASE,
)
from tests.support.integration_cases import (
    use_case_reuse_alternate_df as _alternate_df,
)


@pytest.mark.unit
def test_synthetic_registry_discovers_use_cases(
    synthetic_use_case_registry: None,
    binary_use_case: UseCase,
    multiclass_use_case: UseCase,
) -> None:
    assert get_use_case(binary_use_case.name) is binary_use_case
    assert get_use_case(multiclass_use_case.name) is multiclass_use_case
    with pytest.raises(ValueError, match="Unknown use case"):
        get_use_case("missing")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("classes", "strategy"),
    [
        ((0, 1), "max_f1"),
        ((2, 0, 1), "argmax"),
        ((10, 5, 2, 7), "argmax"),
    ],
)
def test_class_selection_strategy_follows_target_classes(
    classes: tuple[int, ...], strategy: str
) -> None:
    use_case = replace(ALTERNATE_USE_CASE, target_values=ClassTargetValues(classes))
    assert use_case.class_selection_strategy == strategy


@pytest.mark.unit
def test_use_case_rejects_negative_multiclass_label(
    multiclass_use_case: UseCase,
) -> None:
    with pytest.raises(ValueError, match="nonnegative integers"):
        replace(multiclass_use_case, target_values=ClassTargetValues((-1, 0, 1)))


@pytest.mark.unit
def test_target_values_must_match_task() -> None:
    with pytest.raises(ValueError, match="Classification requires class"):
        replace(ALTERNATE_USE_CASE, target_values=ContinuousTargetValues())
    with pytest.raises(ValueError, match="Regression requires continuous"):
        replace(ALTERNATE_USE_CASE, task="regression")


@pytest.mark.unit
def test_split_strategy_contract_validates_time_and_event_metadata() -> None:
    random_case = replace(
        ALTERNATE_USE_CASE, time_column=None, split_strategy="stratified_random"
    )
    data = _alternate_df(2).drop(columns="event_date")
    data["timestamp"] = pd.date_range("2026-01-01", periods=2)
    assert "timestamp" in random_case.validate(data).columns
    with pytest.raises(ValueError, match="require a nonempty time column"):
        replace(ALTERNATE_USE_CASE, time_column=None)
    with pytest.raises(ValueError, match="split strategy"):
        replace(ALTERNATE_USE_CASE, split_strategy="invalid")


@pytest.mark.unit
@pytest.mark.parametrize("feature_column", ["label", "event_date"])
def test_use_case_rejects_target_and_time_as_features(
    feature_column: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="feature_columns must not include target or time columns",
    ):
        UseCase(
            name="invalid",
            description="Invalid use case",
            task="classification",
            target_column="label",
            time_column="event_date",
            feature_schema=create_model("InvalidInput", **{feature_column: (int, ...)}),
            feature_builder_factory=IdentityFeatureBuilder,
        )
