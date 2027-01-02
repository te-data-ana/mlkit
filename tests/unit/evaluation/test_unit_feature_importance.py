"""Test feature importance evaluation utilities."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from mlkit.evaluation.feature_importance import (
    permutation_feature_importance,
    shap_beeswarm,
    shap_beeswarm_regressor,
)
from mlkit.models import IdentityFeatureBuilder, build_model_pipeline


def test_permutation_feature_importance_returns_transformed_features() -> None:
    frame = pd.DataFrame(
        {
            "x": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [1, 0, 1, 0, 1, 0, 1, 0],
        }
    )
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    model = build_model_pipeline(
        model=LogisticRegression(),
        feature_builder=IdentityFeatureBuilder(),
    ).fit(frame, labels)

    results = permutation_feature_importance(
        model=model,
        X=frame,
        y=labels,
        n_repeats=2,
        random_state=42,
    )

    assert results[0].fold is None
    assert results[0].scorer == "roc_auc"
    assert results[0].importances["feature"].tolist() == ["x", "y"]
    assert set(results[0].importances.columns) == {"feature", "mean", "std"}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_repeats": 0}, "n_repeats"),
        ({"n_jobs": 0}, "n_jobs"),
    ],
)
def test_permutation_feature_importance_rejects_invalid_limits(
    kwargs: dict,
    message: str,
) -> None:
    model = build_model_pipeline(
        model=LogisticRegression(),
        feature_builder=IdentityFeatureBuilder(),
    )
    with pytest.raises(ValueError, match=message):
        permutation_feature_importance(
            model=model,
            X=pd.DataFrame({"x": [0, 1]}),
            y=[0, 1],
            **kwargs,
        )


def test_shap_beeswarm_regressor_creates_no_pyplot_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    model = LinearRegression().fit(frame, [0.0, 1.0, 2.0, 3.0])
    monkeypatch.setattr(
        plt, "new_figure_manager", MagicMock(side_effect=AssertionError("pyplot"))
    )

    plot = shap_beeswarm_regressor(model=model, background=frame, X=frame)

    assert plot.figure.axes


def test_shap_beeswarm_regressor_returns_closed_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0, 4.0]})
    model = LinearRegression().fit(frame, [0.0, 1.0, 4.0, 9.0])
    figure = plt.figure()

    class FakeExplainer:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def __call__(self, values):
            del values
            return SimpleNamespace()

    monkeypatch.setattr(
        "mlkit.evaluation.feature_importance.shap.Explainer",
        FakeExplainer,
    )
    monkeypatch.setattr(
        "mlkit.evaluation.feature_importance._beeswarm_figure",
        lambda explanation, max_display: figure,
    )

    plot = shap_beeswarm_regressor(
        model=model,
        background=frame,
        X=frame,
        max_background=2,
        max_samples=2,
        random_state=7,
    )

    assert plot.fold is None
    assert plot.class_label is None
    assert plot.figure is figure
    plt.close(figure)


def test_shap_beeswarm_rejects_invalid_limits_and_multiclass_label() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0]})

    with pytest.raises(ValueError, match="max_background"):
        shap_beeswarm(
            model=LogisticRegression(),
            background=frame,
            X=frame,
            max_background=0,
        )

    model = build_model_pipeline(
        model=LogisticRegression(),
        feature_builder=IdentityFeatureBuilder(),
    ).fit(
        pd.DataFrame({"x": [0, 1, 2]}),
        [0, 1, 2],
    )
    with pytest.raises(ValueError, match="class_label"):
        shap_beeswarm(model, pd.DataFrame({"x": [0, 1]}), pd.DataFrame({"x": [0, 1]}))
