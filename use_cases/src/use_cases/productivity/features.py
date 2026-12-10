"""Categorical feature preparation for productivity."""

from typing import Self

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CATEGORICAL_COLUMNS = ("department", "day", "team")


class ProductivityFeatureBuilder(BaseEstimator, TransformerMixin):
    """Mark team and calendar codes for categorical preprocessing."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> Self:
        """Fit without learning state."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with categorical fields marked for preprocessing."""
        result = X.copy()
        for column in CATEGORICAL_COLUMNS:
            result[column] = result[column].astype("category")
        return result
