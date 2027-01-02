"""Test estimator catalog integration behavior."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.datasets import make_classification, make_regression

from mlkit.models import IdentityFeatureBuilder, build_model_pipeline, create_model


@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize(
    ("task", "expected_type"),
    [("classification", LGBMClassifier), ("regression", LGBMRegressor)],
)
def test_lightgbm_catalog_models_fit_and_predict(
    task: str, expected_type: type[LGBMClassifier] | type[LGBMRegressor]
) -> None:
    model, config = create_model(
        task=task,
        model_alias="lgbm",
        model_params={"n_estimators": 5},
        n_jobs=1,
        random_state=7,
    )
    X, y = (
        make_classification(n_samples=80, n_features=4, random_state=7)
        if task == "classification"
        else make_regression(n_samples=80, n_features=4, random_state=7)
    )

    assert type(model) is expected_type
    assert config["n_estimators"] == 5
    assert model.get_params()["n_jobs"] == config["n_jobs"] == 1
    assert model.get_params()["random_state"] == config["random_state"] == 7
    features = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    pipeline = build_model_pipeline(
        model=model, feature_builder=IdentityFeatureBuilder()
    )
    pipeline.fit(features, y)
    assert np.isfinite(pipeline.predict(features)).all()
    if task == "classification":
        assert pipeline.predict_proba(features).shape == (80, 2)
