import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from mlkit.models import IdentityFeatureBuilder, build_model_pipeline
from mlkit.models.pipelines import _requires_scaling


@pytest.mark.unit
@pytest.mark.parametrize(
    "classifier",
    [
        LogisticRegression(),
        KNeighborsClassifier(),
        SVC(),
    ],
    ids=["logistic-regression", "knn", "svc"],
)
def test_requires_scaling_returns_true_for_scaling_classifiers(
    classifier: LogisticRegression | KNeighborsClassifier | SVC,
) -> None:
    assert _requires_scaling(classifier) is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "classifier",
    [
        DummyClassifier(),
        ExtraTreesClassifier(),
        HistGradientBoostingClassifier(),
        RandomForestClassifier(),
        GaussianNB(),
        DecisionTreeClassifier(),
    ],
    ids=[
        "dummy",
        "extra-trees",
        "hist-gradient-boosting",
        "random-forest",
        "gaussian-nb",
        "decision-tree",
    ],
)
def test_requires_scaling_returns_false_for_non_scaling_classifiers(
    classifier: DummyClassifier
    | ExtraTreesClassifier
    | HistGradientBoostingClassifier
    | RandomForestClassifier
    | GaussianNB
    | DecisionTreeClassifier,
) -> None:
    assert _requires_scaling(classifier) is False


@pytest.mark.unit
def test_classifier_pipeline_contains_expected_steps() -> None:
    pipeline = build_model_pipeline(
        model=LogisticRegression(),
        feature_builder=IdentityFeatureBuilder(),
    )

    assert set(pipeline.named_steps) == {
        "features",
        "preprocessor",
        "model",
    }
