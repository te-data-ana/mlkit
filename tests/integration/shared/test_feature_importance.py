"""Tests for held-out importance and SHAP diagnostics."""

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from mlkit.evaluation import (
    permutation_feature_importance,
    shap_beeswarm,
    shap_beeswarm_regressor,
)
from mlkit.evaluation.feature_importance import _folds, _transformed
from mlkit.models import IdentityFeatureBuilder, build_model_pipeline
from tests.sample_cases import SampleFeatureBuilder


@pytest.fixture
def data() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(4)
    X = pd.DataFrame(
        {
            "signal": rng.normal(size=120),
            "noise": rng.normal(size=120),
            "category": np.tile(["a", "b", "c"], 40),
        }
    )
    return X, (X["signal"].to_numpy() > 0).astype(int)


@pytest.mark.integration
@pytest.mark.parametrize(
    "classifier",
    [LogisticRegression(), DecisionTreeClassifier(random_state=0)],
    ids=["logistic-regression", "decision-tree"],
)
def test_permutation_importance_is_reproducible(
    data: tuple[pd.DataFrame, np.ndarray],
    classifier: LogisticRegression | DecisionTreeClassifier,
) -> None:
    X, y = data
    model = build_model_pipeline(
        model=classifier,
        feature_builder=IdentityFeatureBuilder(),
    ).fit(X.iloc[:80], y[:80])
    first = permutation_feature_importance(model, X.iloc[80:], y[80:], random_state=8)
    second = permutation_feature_importance(
        model, X.iloc[80:], y[80:], random_state=8, n_jobs=2
    )
    pd.testing.assert_frame_equal(first[0].importances, second[0].importances)
    assert first[0].importances.set_index("feature").loc["signal", "mean"] > 0
    assert "category_a" in first[0].importances["feature"].values
    assert first[0].scorer == "roc_auc"


@pytest.mark.integration
def test_calibrated_fold_adapters_preserve_predictions_with_different_categories(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    a = np.flatnonzero(X["category"] != "a")
    b = np.flatnonzero(X["category"] != "b")
    cv = [
        (a, np.flatnonzero(X["category"] == "a")),
        (b, np.flatnonzero(X["category"] == "b")),
    ]
    base = build_model_pipeline(
        model=LogisticRegression(),
        feature_builder=IdentityFeatureBuilder(),
    )
    model = CalibratedClassifierCV(estimator=base, cv=cv, ensemble=True).fit(X, y)
    feature_names = []
    for _, pipeline, fold in _folds(model):
        frame, adapter = _transformed(pipeline, fold, X)
        np.testing.assert_allclose(adapter.predict_proba(frame), fold.predict_proba(X))
        feature_names.append(list(frame.columns))
    assert feature_names[0] != feature_names[1]
    results = permutation_feature_importance(model, X, y, n_repeats=2)
    assert [item.fold for item in results] == [0, 1]
    assert list(results[0].importances.feature) != list(results[1].importances.feature)
    np.testing.assert_allclose(
        model.predict_proba(X),
        np.mean(
            [fold.predict_proba(X) for fold in model.calibrated_classifiers_], axis=0
        ),
    )


@pytest.mark.integration
def test_calibrated_binary_shap_for_classifier_without_predict_proba(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, y = data
    base = build_model_pipeline(
        model=LinearSVC(),
        feature_builder=IdentityFeatureBuilder(),
    )
    model = CalibratedClassifierCV(estimator=base, cv=2).fit(X, y)
    plots = shap_beeswarm(model, X.iloc[:5], X.iloc[5:8], max_background=3)
    assert [item.fold for item in plots] == [0, 1]
    assert all(item.class_label == 1 for item in plots)
    for item in plots:
        plt.close(item.figure)


@pytest.mark.integration
def test_shap_beeswarm_for_fitted_regressor() -> None:
    rng = np.random.default_rng(12)
    X = pd.DataFrame(
        {"lag1": rng.normal(size=40), "dayofweek": rng.integers(0, 7, size=40)}
    )
    y = 2 * X["lag1"] + 0.1 * X["dayofweek"]
    model = LinearRegression().fit(X.iloc[:30], y.iloc[:30])

    plot = shap_beeswarm_regressor(
        model=model,
        background=X.iloc[:20],
        X=X.iloc[20:],
        max_background=5,
        max_samples=4,
        max_display=2,
    )

    assert plot.fold is None
    assert plot.class_label is None
    assert plot.figure.axes
    plt.close(plot.figure)


@pytest.mark.integration
def test_multiclass_calibration_and_engineered_features(
    data: tuple[pd.DataFrame, np.ndarray],
) -> None:
    X, _ = data
    X = X.rename(columns={"signal": "tenure"})
    y = np.digitize(X["tenure"], [-0.5, 0.5])
    base = build_model_pipeline(
        model=LogisticRegression(),
        feature_builder=SampleFeatureBuilder(),
    )
    model = CalibratedClassifierCV(estimator=base, cv=2).fit(X, y)
    results = permutation_feature_importance(model, X, y, n_repeats=2)
    assert all(
        "tenure_twice" in result.importances.feature.values for result in results
    )
    assert all(result.scorer == "roc_auc_ovr" for result in results)


@pytest.mark.integration
def test_multiclass_shap_and_importance(data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, _ = data
    y = np.digitize(X["signal"], [-0.5, 0.5])
    model = build_model_pipeline(
        model=LogisticRegression(),
        feature_builder=IdentityFeatureBuilder(),
    ).fit(X.iloc[:90], y[:90])
    importance = permutation_feature_importance(model, X.iloc[90:], y[90:], n_repeats=2)
    assert importance[0].scorer == "roc_auc_ovr"
    with pytest.raises(ValueError, match="required for multiclass"):
        shap_beeswarm(model, X.iloc[:10], X.iloc[90:95])
    plots = shap_beeswarm(
        model,
        X.iloc[:10],
        X.iloc[90:95],
        class_label=2,
        max_background=5,
        max_samples=3,
    )
    assert plots[0].class_label == 2
    assert plots[0].figure.axes
    plt.close(plots[0].figure)


@pytest.mark.integration
def test_importance_rejects_bad_inputs(data: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = data
    model = build_model_pipeline(
        model=DecisionTreeClassifier(random_state=0),
        feature_builder=IdentityFeatureBuilder(),
    ).fit(X, y)
    with pytest.raises(ValueError, match="n_repeats"):
        permutation_feature_importance(model, X, y, n_repeats=0)
    with pytest.raises(ValueError, match="n_jobs"):
        permutation_feature_importance(model, X, y, n_jobs=0)
    with pytest.raises(ValueError, match="every model class"):
        permutation_feature_importance(model, X.iloc[:3], np.zeros(3))
    with pytest.raises(ValueError, match="Unknown class"):
        shap_beeswarm(model, X.iloc[:3], X.iloc[:3], class_label=9)
