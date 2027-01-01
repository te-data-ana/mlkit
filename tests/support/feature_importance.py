"""Synthetic feature-importance results for tests."""

from collections.abc import Sequence

import pandas as pd

from mlkit.evaluation.feature_importance import FeatureImportance


def features_importance(
    names: Sequence[str], means: Sequence[float]
) -> FeatureImportance:
    """Build feature importance data from ordered feature names and means."""
    return FeatureImportance(
        fold=None,
        importances=pd.DataFrame({"feature": names, "mean": means, "std": 0.0}),
        scorer="roc_auc",
    )
