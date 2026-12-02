"""Tests for selecting transformed features and refitting a pipeline."""

import numpy as np
import pandas as pd
import pytest
from joblib import dump, load
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from mlkit.evaluation import FeatureImportance
from mlkit.models import IdentityFeatureBuilder, build_classifier_pipeline
from mlkit.training import build_selected_pipeline, select_influential_features


def importance(names, means):
    return FeatureImportance(
        fold=None,
        importances=pd.DataFrame({"feature": names, "mean": means, "std": 0.0}),
        scorer="roc_auc",
    )


@pytest.mark.unit
def test_select_features_exclusive_threshold_and_refit():
    selection = select_influential_features(importance(["x", "z"], [0.2, 0.0]))
    assert selection.selected == ("x",)
    assert selection.dropped == ("z",)
    X = pd.DataFrame({"x": np.arange(20), "z": np.arange(20) % 2})
    y = np.array([0] * 10 + [1] * 10)
    original = build_classifier_pipeline(
        LogisticRegression(), IdentityFeatureBuilder()
    ).fit(X, y)
    selected = build_selected_pipeline(original, selection).fit(X, y)
    assert list(selected.named_steps["preprocessor"].get_feature_names_out()) == ["x"]
    assert selected.predict(X).shape == (20,)
    assert original.named_steps["classifier"].n_features_in_ == 2


@pytest.mark.unit
def test_selection_rejects_empty_duplicate_and_missing_features():
    with pytest.raises(ValueError, match="No transformed features"):
        select_influential_features(importance(["x"], [0.0]))
    with pytest.raises(ValueError, match="unique"):
        select_influential_features(importance(["x", "x"], [1, 1]))
    selection = select_influential_features(importance(["missing"], [1]))
    model = build_selected_pipeline(
        build_classifier_pipeline(LogisticRegression(), IdentityFeatureBuilder()),
        selection,
    )
    with pytest.raises(ValueError, match="missing after fit"):
        model.fit(pd.DataFrame({"x": [0, 1]}), [0, 1])


@pytest.mark.unit
def test_selected_pipeline_works_in_calibration_and_survives_serialization(tmp_path):
    X = pd.DataFrame({"x": np.arange(60), "z": np.arange(60) % 2})
    y = np.array([0, 1] * 30)
    selection = select_influential_features(importance(["x", "z"], [0, 1]))
    base = build_selected_pipeline(
        build_classifier_pipeline(LogisticRegression(), IdentityFeatureBuilder()),
        selection,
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
