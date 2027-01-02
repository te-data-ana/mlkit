"""Test early stopping utilities."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from mlkit.config.schemas import (
    EarlyStoppingConfig,
)
from mlkit.models import IdentityFeatureBuilder, build_model_pipeline
from mlkit.training.early_stopping import stopping_metadata, with_early_stopping
from mlkit.use_cases import UseCase


@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize(
    "params",
    [{"metric": "auc"}, {"boosting_type": "dart"}, {"early_stopping_round": 3}],
)
def test_early_stopping_rejects_conflicting_parameters(
    regression_use_case: UseCase, params: dict[str, Any]
) -> None:
    X = pd.DataFrame({"amount": range(40), "cycle": range(40)})
    pipeline = with_early_stopping(
        pipeline=build_model_pipeline(
            model=LGBMRegressor(n_jobs=1, **params),
            feature_builder=IdentityFeatureBuilder(),
        ),
        use_case=regression_use_case,
        config=EarlyStoppingConfig(),
        random_state=7,
    )
    with pytest.raises(ValueError, match="conflicts|dart"):
        pipeline.fit(
            X, np.arange(40), split_metadata=stopping_metadata(regression_use_case, X)
        )


@pytest.mark.parametrize(
    ("strategy", "column", "expected"),
    [
        ("temporal", "event_date", ["event_date"]),
        ("group_random", "group", ["group"]),
        ("stratified_random", None, []),
    ],
)
def test_stopping_metadata_returns_only_required_split_column(
    binary_use_case: UseCase,
    strategy: str,
    column: str | None,
    expected: list[str],
) -> None:
    use_case = replace(
        binary_use_case,
        split_strategy=strategy,
        time_column=column if strategy == "temporal" else None,
        group_column=column if strategy == "group_random" else None,
        metadata_fields=(
            {**binary_use_case.metadata_fields, "group": str}
            if strategy == "group_random"
            else binary_use_case.metadata_fields
        ),
    )
    frame = pd.DataFrame(
        {"age": [20, 30], "event_date": pd.date_range("2026-01-01", periods=2)}
    )
    if column is not None:
        frame[column] = (
            ["g1", "g2"] if strategy == "group_random" else frame["event_date"]
        )

    metadata = stopping_metadata(use_case, data=frame)

    assert metadata.columns.tolist() == expected


def test_stopping_metadata_rejects_missing_temporal_column(
    binary_use_case: UseCase,
) -> None:
    use_case = replace(
        binary_use_case,
        split_strategy="temporal",
        time_column="event_date",
    )
    with pytest.raises(ValueError, match="Early stopping requires"):
        stopping_metadata(use_case, data=pd.DataFrame({"age": [20]}))


def test_with_early_stopping_wraps_lightgbm_pipeline(
    regression_use_case: UseCase,
) -> None:
    pipeline = build_model_pipeline(
        model=LGBMRegressor(n_estimators=100, n_jobs=1),
        feature_builder=IdentityFeatureBuilder(),
    )
    wrapped = with_early_stopping(
        pipeline=pipeline,
        use_case=regression_use_case,
        config=EarlyStoppingConfig(),
        random_state=11,
    )

    assert wrapped.strategy == "random"
    assert wrapped.task == "regression"
    assert wrapped.random_state == 11
    assert wrapped.n_estimators_cap == 100
