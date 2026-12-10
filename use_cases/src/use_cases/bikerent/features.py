"""Feature transformation for the bikerent use case."""

from typing import Self

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CATEGORICAL_COLUMNS = ("season", "mnth", "hr", "weekday", "weathersit")


class BikerentFeatureBuilder(BaseEstimator, TransformerMixin):
    """Mark coded calendar and weather categories for preprocessing."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> Self:
        """Fit without learning state."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with categorical codes marked for one-hot encoding."""
        result = X.copy()
        for column in CATEGORICAL_COLUMNS:
            result[column] = result[column].astype("category")
        return result
