"""Test configured calibration methods in classification workflows."""

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC

from mlkit.training.model_training import fit_estimator
from tests.support.cases import SIGNAL_USE_CASE


@pytest.mark.parametrize(
    "classifier",
    [LogisticRegression(), LinearSVC(), SVC(kernel="rbf")],
    ids=["logistic-regression", "linear-svc", "svc"],
)
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_fit_estimator_supports_configured_methods(
    classifier: LogisticRegression | LinearSVC | SVC,
    method: str,
) -> None:
    timestamps = pd.date_range("2026-01-01", periods=40)
    labels = pd.Series(np.tile([0, 1], 20))
    train_df = pd.DataFrame(
        {
            "signal": np.arange(len(labels), dtype=float),
            "target": labels,
            "reference_date": timestamps,
        }
    )

    features = train_df[["signal"]]

    model = fit_estimator(
        estimator=classifier,
        train_df=train_df,
        use_case=SIGNAL_USE_CASE,
        method=method,
        n_splits=3,
    )

    assert isinstance(model, CalibratedClassifierCV)
    assert model.predict_proba(features).shape == (40, 2)
