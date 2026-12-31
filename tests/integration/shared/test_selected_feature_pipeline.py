"""Tests for selecting transformed features and refitting a pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from joblib import dump, load
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from mlkit.models import IdentityFeatureBuilder, build_model_pipeline
from mlkit.training import build_selected_pipeline, select_influential_features
from tests.support.integration_cases import (
    features_importance as importance,
)


@pytest.mark.integration
def test_select_features_exclusive_threshold_and_refit() -> None:
    selection = select_influential_features(importance(["x", "z"], [0.2, 0.0]))
    assert selection.selected == ("x",)
    assert selection.dropped == ("z",)
    X = pd.DataFrame({"x": np.arange(20), "z": np.arange(20) % 2})
    y = np.array([0] * 10 + [1] * 10)
    original = build_model_pipeline(
        model=LogisticRegression(),
        feature_builder=IdentityFeatureBuilder(),
    ).fit(X, y)
    selected = build_selected_pipeline(original, selection).fit(X, y)
    assert list(selected.named_steps["preprocessor"].get_feature_names_out()) == ["x"]
    assert selected.predict(X).shape == (20,)
    assert original.named_steps["model"].n_features_in_ == 2


@pytest.mark.integration
def test_selected_pipeline_works_in_calibration_and_survives_serialization(
    tmp_path: Path,
) -> None:
    X = pd.DataFrame({"x": np.arange(60), "z": np.arange(60) % 2})
    y = np.array([0, 1] * 30)
    selection = select_influential_features(importance(["x", "z"], [0, 1]))
    base = build_selected_pipeline(
        pipeline=build_model_pipeline(
            model=LogisticRegression(),
            feature_builder=IdentityFeatureBuilder(),
        ),
        selection=selection,
    )
    model = CalibratedClassifierCV(estimator=base, cv=3).fit(X, y)
    path = tmp_path / "model.joblib"
    dump(model, path)
    restored = load(path)
    np.testing.assert_allclose(restored.predict_proba(X), model.predict_proba(X))
    for fold in restored.calibrated_classifiers_:
        assert list(
            fold.estimator.named_steps["preprocessor"].get_feature_names_out()
        ) == ["z"]
