import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.datasets import make_classification, make_regression
from sklearn.svm import SVC, LinearSVC

from mlkit.models import IdentityFeatureBuilder, build_model_pipeline, create_model


@pytest.mark.unit
@pytest.mark.parametrize(
    ("alias", "expected_type"),
    [("lsvm", LinearSVC), ("svm", SVC)],
)
def test_svm_catalog_returns_unwrapped_estimators(
    alias: str,
    expected_type: type[LinearSVC] | type[SVC],
) -> None:
    classifier, config = create_model(
        task="classification", model_alias=alias, model_params={}
    )

    assert type(classifier) is expected_type
    assert config["model_name"] == expected_type.__name__
    if alias == "svm":
        assert classifier.kernel == "rbf"


@pytest.mark.unit
def test_seed_is_applied_only_to_supported_classifiers() -> None:
    tree, tree_config = create_model(
        task="classification", model_alias="dt", model_params={}, random_state=7
    )
    bayes, bayes_config = create_model(
        task="classification", model_alias="nb", model_params={}, random_state=7
    )
    assert tree.get_params()["random_state"] == tree_config["random_state"] == 7
    assert "random_state" not in bayes.get_params()
    assert "random_state" not in bayes_config


@pytest.mark.unit
def test_catalog_dispatches_shared_aliases_by_task() -> None:
    classifier, _ = create_model(
        task="classification", model_alias="dummy", model_params={}
    )
    regressor, _ = create_model(task="regression", model_alias="dummy", model_params={})
    assert classifier.get_params()["strategy"] == "most_frequent"
    assert regressor.get_params()["strategy"] == "mean"
    with pytest.raises(ValueError, match="does not support"):
        create_model(task="regression", model_alias="nb", model_params={})


@pytest.mark.integration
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
