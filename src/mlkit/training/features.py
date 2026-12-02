from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from mlkit.evaluation.feature_importance import FeatureImportance


def select_feature_columns(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    data_name: str,
) -> pd.DataFrame:
    """Return only declared model features, failing on missing columns.

    Args:
        df: DataFrame containing model features and any passthrough columns.
        feature_columns: Ordered use-case model feature names.
        data_name: Label used to identify the failing data split.

    Returns:
        DataFrame with only the requested model features, in contract order.

    Raises:
        ValueError: If any declared model feature is missing.
    """
    missing_columns = [column for column in feature_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(
            f"{data_name} data is missing required use-case feature columns: "
            f"{', '.join(missing_columns)}."
        )
    return df.loc[:, list(feature_columns)]


@dataclass(frozen=True)
class FeatureSelection:
    """Selected and dropped transformed features with their importance scores."""

    selected: tuple[str, ...]
    dropped: tuple[str, ...]
    importances: pd.DataFrame
    fold: int | None
    threshold: float


def select_influential_features(
    importance: FeatureImportance, *, threshold: float = 0.0
) -> FeatureSelection:
    """Select features whose mean permutation score decrease exceeds a cutoff.

    Args:
        importance: Held-out importance for a single model or calibration fold.
        threshold: Exclusive minimum mean importance.

    Returns:
        Selected and dropped feature names in transformed feature order.

    Raises:
        ValueError: If the input is invalid or no features pass the cutoff.
    """
    table = importance.importances
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite.")
    if not isinstance(table, pd.DataFrame) or not {"feature", "mean", "std"}.issubset(
        table.columns
    ):
        raise ValueError("Importance must contain feature, mean, and std columns.")
    names = table["feature"]
    if (
        table.empty
        or not names.map(lambda value: isinstance(value, str) and bool(value)).all()
        or names.duplicated().any()
    ):
        raise ValueError("Importance feature names must be nonempty and unique.")
    try:
        means = table["mean"].to_numpy(dtype=float)
        stds = table["std"].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Importance values must be finite numbers.") from exc
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds < 0).any():
        raise ValueError(
            "Importance values must be finite and standard deviations nonnegative."
        )
    mask = means > threshold
    if not mask.any():
        raise ValueError("No transformed features exceed the importance threshold.")
    return FeatureSelection(
        selected=tuple(names[mask]),
        dropped=tuple(names[~mask]),
        importances=table.copy(),
        fold=importance.fold,
        threshold=threshold,
    )


class _SelectedPreprocessor(TransformerMixin, BaseEstimator):
    """Selects specific transformed features.
    Selects only the chosen features from the transformed output.
    """

    def __init__(
        self, preprocessor: BaseEstimator, feature_names: tuple[str, ...]
    ) -> None:
        self.preprocessor = preprocessor
        self.feature_names = feature_names

    def fit(self, X: pd.DataFrame, y: object = None) -> Self:
        self.preprocessor_ = clone(self.preprocessor).fit(X, y)
        names = list(self.preprocessor_.get_feature_names_out())
        if len(set(names)) != len(names):
            raise ValueError("Transformed feature names must be unique.")
        missing = [name for name in self.feature_names if name not in names]
        if missing:
            raise ValueError(
                f"Selected transformed features missing after fit: {', '.join(missing)}."
            )
        self.indices_ = [names.index(name) for name in self.feature_names]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "indices_")
        return self.preprocessor_.transform(X)[:, self.indices_]

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        check_is_fitted(self, "indices_")
        return np.asarray(self.feature_names, dtype=object)


def build_selected_pipeline(
    pipeline: Pipeline, selection: FeatureSelection
) -> Pipeline:
    """Clone a pipeline with transformed feature selection before its classifier.

    Args:
        pipeline: Fitted or unfitted MLkit classifier pipeline.
        selection: Selected transformed names from held-out importance.

    Returns:
        An unfitted clone that learns preprocessing and selects by name on fit.

    Raises:
        ValueError: If the pipeline or selected names are invalid.
    """
    if not isinstance(pipeline, Pipeline) or list(pipeline.named_steps) != [
        "features",
        "preprocessor",
        "classifier",
    ]:
        raise ValueError("Expected a features/preprocessor/classifier pipeline.")
    if not selection.selected or len(set(selection.selected)) != len(
        selection.selected
    ):
        raise ValueError("Selected feature names must be nonempty and unique.")
    result = clone(pipeline)
    result.set_params(
        preprocessor=_SelectedPreprocessor(
            preprocessor=result.named_steps["preprocessor"],
            feature_names=selection.selected,
        )
    )
    return result
