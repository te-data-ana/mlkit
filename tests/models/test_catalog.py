import pytest
from sklearn.svm import SVC, LinearSVC

from mlkit.models import create_model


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
