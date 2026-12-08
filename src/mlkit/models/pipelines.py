"""Pipelines for tabular models with feature engineering and preprocessing."""

from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from .preprocessing import create_preprocessor


def _requires_scaling(estimator: BaseEstimator) -> bool:
    """Determine whether an estimator belongs to a scaling-sensitive family.

    Args:
        estimator: Scikit-learn estimator whose module is inspected.

    Returns:
        ``True`` for linear-model, SVM, and neighbor estimators; otherwise
        ``False``.
    """
    module = estimator.__class__.__module__

    return module.startswith(
        (
            "sklearn.linear_model",
            "sklearn.svm",
            "sklearn.neighbors",
            "sklearn.calibration",
        )
    )


def build_model_pipeline(
    model: BaseEstimator,
    feature_builder: BaseEstimator,
    num_impute_strategy: str = "median",
    cat_impute_strategy: str = "most_frequent",
) -> Pipeline:
    """Build a feature-engineering, preprocessing, and model pipeline.

    Args:
        model: Scikit-learn estimator to use as the final pipeline step.
        feature_builder: Use-case-specific feature transformer.
        num_impute_strategy: Imputation strategy for numeric columns.
        cat_impute_strategy: Imputation strategy for categorical columns.

    Returns:
        Pipeline containing feature engineering, preprocessing, and the
        supplied estimator. Scaling is enabled for scaling-sensitive models.
    """

    scale = _requires_scaling(model)
    preprocessor = create_preprocessor(
        scale=scale,
        num_impute_strategy=num_impute_strategy,
        cat_impute_strategy=cat_impute_strategy,
    )

    return Pipeline(
        steps=[
            ("features", feature_builder),
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
