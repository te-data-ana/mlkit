"""Feature transformation for RT-IoT2022 traffic."""

from typing import Self

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CATEGORICAL_COLUMNS = ("proto", "service")


class IotnwFeatureBuilder(BaseEstimator, TransformerMixin):
    """Mark protocol and service as categorical features."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> Self:
        """Fit without learning state."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with categorical network attributes marked."""
        result = X.copy()
        for column in CATEGORICAL_COLUMNS:
            result[column] = result[column].astype("category")
        return result
