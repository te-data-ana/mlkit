"""Permutation importance and SHAP diagnostics for fitted classifier pipelines."""

from copy import copy
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import shap
from joblib import parallel_backend
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, is_regressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class FeatureImportance:
    """Permutation score decreases for one fitted pipeline or calibration fold."""

    fold: int | None
    importances: pd.DataFrame
    scorer: str


@dataclass(frozen=True)
class BeeswarmPlot:
    """SHAP beeswarm figure for one fitted regressor or calibration fold."""

    fold: int | None
    class_label: Any
    figure: Figure


class _TransformedClassifier(ClassifierMixin, BaseEstimator):
    """Wraps a fitted classifier to match transformed features.
    Matches the transformed features of a pipeline to the original classifier.
    Used in permutation importance and SHAP calculations.
    """

    def __init__(self, estimator: Any, classes: np.ndarray) -> None:
        self.estimator = estimator
        self.classes_ = classes

    def fit(self, X: Any, y: Any = None) -> "_TransformedClassifier":
        raise RuntimeError("The transformed classifier is already fitted.")

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator.predict_proba(np.asarray(X))

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _TransformedRegressor(RegressorMixin, BaseEstimator):
    """Expose a fitted regressor on its transformed input features."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X: Any, y: Any = None) -> "_TransformedRegressor":
        raise RuntimeError("The transformed regressor is already fitted.")

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator.predict(np.asarray(X)))


def _folds(model: BaseEstimator) -> list[tuple[int | None, Pipeline, Any]]:
    """Extract fitted pipelines and their corresponding prediction objects.

    Args:
        model: Fitted pipeline or calibrated classifier containing pipelines.

    Returns:
        Tuples of fold index, pipeline, and predictor. For a non-calibrated
        model the sole index is None and the predictor is the model itself.

    Raises:
        ValueError: If a pipeline does not have the expected steps.
    """
    check_is_fitted(model)
    if isinstance(model, CalibratedClassifierCV):
        folds = [
            (i, fold.estimator, fold)
            for i, fold in enumerate(model.calibrated_classifiers_)
        ]
    else:
        folds = [(None, model, model)]
    for _, pipeline, _ in folds:
        if not isinstance(pipeline, Pipeline) or list(pipeline.named_steps) != [
            "features",
            "preprocessor",
            "model",
        ]:
            raise ValueError("Expected a fitted features/preprocessor/model pipeline.")
    return folds


def _transformed(
    pipeline: Pipeline, predictor: Any, X: pd.DataFrame
) -> tuple[pd.DataFrame, _TransformedClassifier | _TransformedRegressor]:
    """Transform features and wrap the fitted predictor.

    Args:
        pipeline: Fitted feature and model pipeline.
        predictor: Pipeline or calibrated fold to reproduce.
        X: Nonempty input features with unique columns.

    Returns:
        Transformed feature frame and a predictor operating on that frame.

    Raises:
        ValueError: If inputs or transformed features are invalid, or the
            adapter does not reproduce the original predictor.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("Input must be a nonempty DataFrame with unique columns.")
    preprocessor = pipeline.named_steps["preprocessor"]
    values = preprocessor.transform(pipeline.named_steps["features"].transform(X))
    names = list(preprocessor.get_feature_names_out())
    if not names or len(set(names)) != len(names):
        raise ValueError("Transformed feature names must be nonempty and unique.")
    frame = pd.DataFrame(values, columns=names, index=X.index)
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Transformed features must contain only finite numbers.")
    if predictor is pipeline:
        transformed_predictor = pipeline.named_steps["model"]
    else:
        transformed_predictor = copy(predictor)
        transformed_predictor.estimator = pipeline.named_steps["model"]
    if predictor is pipeline and is_regressor(transformed_predictor):
        adapter = _TransformedRegressor(transformed_predictor)
        if not np.allclose(adapter.predict(frame), predictor.predict(X)):
            raise ValueError("Transformed predictor does not match the fitted model.")
        return frame, adapter
    classes = predictor.classes_ if predictor is pipeline else predictor.classes
    adapter = _TransformedClassifier(transformed_predictor, np.asarray(classes))
    if not np.allclose(adapter.predict_proba(frame), predictor.predict_proba(X)):
        raise ValueError("Transformed predictor does not match the fitted model.")
    return frame, adapter


def _class_probability(
    values: np.ndarray, *, adapter: _TransformedClassifier, index: int
) -> np.ndarray:
    """Get class probability for a given index.

    Args:
        values: Transformed features.
        adapter: Wrapped classifier.
        index: Class index.

    Returns:
        Class probabilities for the given index.
    """
    return adapter.predict_proba(values)[:, index]


def _prepare_shap_inputs(
    background: pd.DataFrame,
    X: pd.DataFrame,
    *,
    max_background: int,
    max_samples: int,
    max_display: int,
    random_state: int,
    require_matching_columns: bool = False,
    require_numeric_values: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate shared SHAP inputs, apply optional frame checks, then sample.

    Args:
        background: Background feature rows.
        X: Feature rows to explain.
        max_background: Maximum number of sampled background rows.
        max_samples: Maximum number of sampled explanation rows.
        max_display: Maximum number of features to display; must be positive.
        random_state: Seed used to sample both frames.
        require_matching_columns: Require identical feature names and order.
        require_numeric_values: Require finite numeric values in both frames.

    Returns:
        Sampled background and explanation frames, respectively.

    Raises:
        ValueError: If limits or input frames fail validation.
    """
    for name, value in (
        ("max_background", max_background),
        ("max_samples", max_samples),
        ("max_display", max_display),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    for name, frame in (("background", background), ("X", X)):
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f"{name} must be a nonempty DataFrame.")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} must have unique columns.")
    if require_matching_columns and list(background.columns) != list(X.columns):
        raise ValueError("Background and explanation features do not match.")
    if require_numeric_values:
        for name, frame in (("background", background), ("X", X)):
            try:
                finite = np.isfinite(frame.to_numpy(dtype=float)).all()
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name} must contain only finite numeric values."
                ) from exc
            if not finite:
                raise ValueError(f"{name} must contain only finite numeric values.")

    return (
        background.sample(
            n=min(len(background), max_background), random_state=random_state
        ),
        X.sample(n=min(len(X), max_samples), random_state=random_state),
    )


def permutation_feature_importance(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: Any,
    *,
    scoring: str | None = None,
    n_repeats: int = 5,
    random_state: int = 42,
    n_jobs: int = 1,
) -> list[FeatureImportance]:
    """Measure held-out permutation score decreases for each transformed feature.

    Args:
        model: Fitted MLkit pipeline or calibrated pipeline ensemble.
        X: Independent raw feature rows, not used to fit the model.
        y: Corresponding ground-truth labels.
        scoring: Scikit-learn scorer name. Defaults to binary ROC AUC or
            macro one-vs-rest multiclass ROC AUC.
        n_repeats: Number of permutations per feature.
        random_state: Seed used for permutation.
        n_jobs: CPU budget for feature-wise parallel permutation.

    Returns:
        One result per calibrated fold, or one result with ``fold=None``.
        Rows follow transformed feature order and include mean and standard
        deviation of the score decrease.

    Raises:
        ValueError: If the model, data, scorer, or repeat count is invalid.
    """
    if type(n_repeats) is not int or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer.")
    if type(n_jobs) is not int or n_jobs == 0 or n_jobs < -1:
        raise ValueError("n_jobs must be a positive integer or -1.")
    labels = np.asarray(y)
    if labels.ndim != 1 or len(labels) != len(X):
        raise ValueError("y must contain one label per input row.")
    results = []
    for fold, pipeline, predictor in _folds(model):
        frame, adapter = _transformed(pipeline, predictor, X)
        scorer = scoring or (
            "neg_mean_absolute_error"
            if isinstance(adapter, _TransformedRegressor)
            else "roc_auc"
            if len(adapter.classes_) == 2
            else "roc_auc_ovr"
        )
        get_scorer(scorer)
        if isinstance(adapter, _TransformedClassifier) and set(labels) != set(
            adapter.classes_
        ):
            raise ValueError("The holdout labels must contain every model class.")
        with (
            threadpool_limits(limits=1),
            parallel_backend("loky", inner_max_num_threads=1),
        ):
            values = permutation_importance(
                adapter,
                frame,
                labels,
                scoring=scorer,
                n_repeats=n_repeats,
                random_state=random_state,
                n_jobs=n_jobs,
            )
        results.append(
            FeatureImportance(
                fold=fold,
                importances=pd.DataFrame(
                    {
                        "feature": frame.columns,
                        "mean": values.importances_mean,
                        "std": values.importances_std,
                    }
                ),
                scorer=scorer,
            )
        )
    return results


def shap_beeswarm(
    model: BaseEstimator,
    background: pd.DataFrame,
    X: pd.DataFrame,
    *,
    class_label: Any = None,
    max_background: int = 100,
    max_samples: int = 100,
    max_display: int = 10,
    random_state: int = 42,
) -> list[BeeswarmPlot]:
    """Create class-specific SHAP beeswarm figures in probability units.

    Args:
        model: Fitted MLkit pipeline or calibrated pipeline ensemble.
        background: Raw rows defining the SHAP background distribution.
        X: Raw rows to explain.
        class_label: Class to explain; defaults to the second binary class.
            Required for multiclass models.
        max_background: Maximum sampled background rows.
        max_samples: Maximum sampled explanation rows.
        max_display: Maximum features displayed.
        random_state: Seed for row sampling and SHAP permutation.

    Returns:
        One figure per calibrated fold, or one figure with ``fold=None``.

    Raises:
        ValueError: If inputs, class, or sampling limits are invalid.
    """
    background, X = _prepare_shap_inputs(
        background,
        X,
        max_background=max_background,
        max_samples=max_samples,
        max_display=max_display,
        random_state=random_state,
    )
    results = []
    for fold, pipeline, predictor in _folds(model):
        bg, adapter = _transformed(pipeline, predictor, background)
        frame, _ = _transformed(pipeline, predictor, X)
        if list(bg.columns) != list(frame.columns):
            raise ValueError("Background and explanation features do not match.")
        if isinstance(adapter, _TransformedRegressor):
            if class_label is not None:
                raise ValueError("Regression explanations have no class label.")
            label = None
            predict = adapter.predict
        else:
            classes = adapter.classes_
            if class_label is None and len(classes) != 2:
                raise ValueError("class_label is required for multiclass models.")
            label = classes[1] if class_label is None else class_label
            matches = np.flatnonzero(classes == label)
            if len(matches) != 1:
                raise ValueError(f"Unknown class label: {label!r}.")
            index = int(matches[0])
            predict = partial(_class_probability, adapter=adapter, index=index)

        explainer = shap.Explainer(
            predict,
            bg,
            algorithm="permutation",
            seed=random_state,
        )
        explanation = explainer(frame)
        figure = _beeswarm_figure(explanation, max_display=max_display)
        results.append(BeeswarmPlot(fold=fold, class_label=label, figure=figure))
    return results


def shap_beeswarm_regressor(
    model: BaseEstimator,
    background: pd.DataFrame,
    X: pd.DataFrame,
    *,
    max_background: int = 100,
    max_samples: int = 100,
    max_display: int = 10,
    random_state: int = 42,
) -> BeeswarmPlot:
    """Create a SHAP beeswarm for a fitted single-output regressor.

    Args:
        model: Fitted scikit-learn regressor.
        background: Numeric feature rows defining the SHAP background.
        X: Numeric feature rows to explain.
        max_background: Maximum sampled background rows.
        max_samples: Maximum sampled explanation rows.
        max_display: Maximum features displayed.
        random_state: Seed for row sampling and SHAP permutation.

    Returns:
        SHAP beeswarm plot with ``fold=None`` and ``class_label=None``.

    Raises:
        ValueError: If the model or feature frames are invalid.
    """
    background, X = _prepare_shap_inputs(
        background,
        X,
        max_background=max_background,
        max_samples=max_samples,
        max_display=max_display,
        random_state=random_state,
        require_matching_columns=True,
        require_numeric_values=True,
    )
    if not is_regressor(model):
        raise ValueError("model must be a fitted regressor.")
    check_is_fitted(model)
    predictions = np.asarray(model.predict(X), dtype=float)
    if (
        predictions.ndim != 1
        or len(predictions) != len(X)
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("model must return one finite prediction per input row.")
    explainer = shap.Explainer(
        model.predict,
        background,
        algorithm="permutation",
        seed=random_state,
    )
    explanation = explainer(X)
    figure = _beeswarm_figure(explanation, max_display=max_display)
    return BeeswarmPlot(fold=None, class_label=None, figure=figure)


def _beeswarm_figure(explanation: Any, *, max_display: int) -> Figure:
    """Render one SHAP explanation as a beeswarm figure.

    Args:
        explanation: SHAP explanation object.
        max_display: Max features to show.

    Returns:
        Matplotlib figure with beeswarm plot.
    """
    # Avoid pyplot: its GUI backends can abort when figures are garbage-collected.
    figure = Figure(figsize=(12, max_display * 2 / 3))
    shap.plots.beeswarm(
        explanation,
        max_display=max_display,
        ax=figure.subplots(),
        show=False,
        plot_size=None,
    )
    figure.tight_layout()
    figure.subplots_adjust(left=0.35)
    return figure
