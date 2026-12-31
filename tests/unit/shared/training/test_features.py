"""Tests for selecting transformed features and refitting a pipeline."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from mlkit.models import IdentityFeatureBuilder, build_model_pipeline
from mlkit.training import build_selected_pipeline, select_influential_features
from mlkit.training.features import aggregate_fold_importances
from tests.support.integration_cases import (
    features_importance as importance,
)


@pytest.mark.unit
def test_selection_rejects_empty_duplicate_and_missing_features() -> None:
    with pytest.raises(ValueError, match="No transformed features"):
        select_influential_features(importance(["x"], [0.0]))
    with pytest.raises(ValueError, match="unique"):
        select_influential_features(importance(["x", "x"], [1, 1]))
    selection = select_influential_features(importance(["missing"], [1]))
    model = build_selected_pipeline(
        pipeline=build_model_pipeline(
            model=LogisticRegression(),
            feature_builder=IdentityFeatureBuilder(),
        ),
        selection=selection,
    )
    with pytest.raises(ValueError, match="missing after fit"):
        model.fit(pd.DataFrame({"x": [0, 1]}), [0, 1])


@pytest.mark.unit
def test_aggregate_importances_uses_only_shared_features() -> None:
    first = importance(["x", "only_first", "z"], [0.2, 0.9, 0.1])
    second = importance(["z", "x", "only_second"], [0.3, 0.4, 0.8])
    aggregate, excluded = aggregate_fold_importances([first, second])
    assert aggregate.importances.feature.tolist() == ["x", "z"]
    np.testing.assert_allclose(aggregate.importances["mean"], [0.3, 0.2])
    assert excluded == ("only_first", "only_second")
    with pytest.raises(ValueError, match="shared"):
        aggregate_fold_importances([first, importance(["other"], [0.1])])
