"""Test the forecasting PyFunc model interface."""

from types import SimpleNamespace

import pandas as pd
import pytest

from mlkit.forecasting import pyfunc
from mlkit.forecasting.pyfunc import ForecastPythonModel
from mlkit.use_cases import ForecastingUseCase


def test_forecast_pyfunc_predict_rejects_params(
    forecast_case: ForecastingUseCase,
) -> None:
    model = ForecastPythonModel(
        use_case=forecast_case,
        result=SimpleNamespace(
            model=object(),
            features=SimpleNamespace(fourier=False),
            min_history=12,
            series_ids=("a",),
            cutoff=pd.Timestamp("2020-01-01"),
        ),
    )

    with pytest.raises(ValueError, match="prediction parameters"):
        model.predict(context=None, model_input=pd.DataFrame(), params={"h": 1})


def test_forecast_pyfunc_splits_dynamic_history_and_future(
    oracle_case: ForecastingUseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = pd.DataFrame(
        {
            "zone": ["a", "a"],
            "time": pd.to_datetime(
                ["2020-01-01", "2020-01-01 00:10"],
                format="mixed",
            ),
            "target": [1.0, 2.0],
            "temperature": [10.0, 11.0],
            "wind_speed": [1.0, 1.0],
        }
    )
    future = pd.DataFrame(
        {
            "zone": ["a"],
            "time": pd.to_datetime(["2020-01-01 00:20"]),
            "target": [None],
            "temperature": [12.0],
            "wind_speed": [1.0],
        }
    )
    captured = {}

    def fake_predict_forecast(**kwargs):
        captured.update(kwargs)
        return pd.DataFrame({"zone": ["a"], "time": ["future"], "prediction": [3.0]})

    monkeypatch.setattr(pyfunc, "predict_forecast", fake_predict_forecast)
    model = ForecastPythonModel(
        use_case=oracle_case,
        result=SimpleNamespace(
            model=object(),
            features=SimpleNamespace(fourier=False),
            min_history=2,
            series_ids=("a",),
            cutoff=pd.Timestamp("2020-01-01"),
        ),
    )

    result = model.predict(
        context=None,
        model_input=pd.concat([observed, future], ignore_index=True),
    )

    assert result["prediction"].tolist() == [3.0]
    assert "target" not in captured["future_df"].columns
    assert len(captured["history_df"]) == 2
    assert len(captured["future_df"]) == 1
