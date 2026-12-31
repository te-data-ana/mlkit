"""Tests for traffic preparation and forecasting."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _case_support import (
    traffic_history as _history,
)
from use_cases.traffic import TRAFFIC_USE_CASE

from mlkit.config.forecasting import ForecastFeatures
from mlkit.forecasting.training import predict_forecast


@pytest.mark.usecase
@pytest.mark.unit
def test_negative_predictions_are_clipped_and_nonfinite_rejected() -> None:
    history = _history()
    cutoff = history.date_time.iloc[-1]
    future = pd.DataFrame(
        {
            "station": "i94_westbound_301",
            "date_time": pd.date_range(
                cutoff + pd.Timedelta(hours=1), periods=168, freq="h"
            ),
            "temp": 280.0,
            "clouds_all": 40.0,
        }
    )

    class Model:
        ts = SimpleNamespace(lag_transforms={}, target_transforms=[])
        value = -1.0

        def predict(
            self, *, h: int, new_df: pd.DataFrame, X_df: pd.DataFrame
        ) -> pd.DataFrame:
            return X_df[["station", "date_time"]].assign(forecast=self.value)

    model = Model()
    args = {
        "model": model,
        "use_case": TRAFFIC_USE_CASE,
        "features": ForecastFeatures(),
        "history_df": history,
        "min_history": 24,
        "series_ids": ("i94_westbound_301",),
        "fitted_cutoff": cutoff,
        "future_df": future,
    }
    assert predict_forecast(**args).prediction.eq(0).all()
    model.value = -np.inf
    with pytest.raises(ValueError, match="non-finite"):
        predict_forecast(**args)
