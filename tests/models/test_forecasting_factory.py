"""Tests for forecast model construction."""

from dataclasses import replace

import pandas as pd
import pytest
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import LocalStandardScaler

from mlkit.models import create_forecast_model
from mlkit.use_cases import ForecastingUseCase


@pytest.mark.unit
def test_forecast_factory_uses_regression_catalog(
    forecast_case: ForecastingUseCase,
) -> None:
    model, config = create_forecast_model(forecast_case, "linreg")
    assert model.freq == forecast_case.frequency
    assert config["model_alias"] == "linreg"
    assert config["model_name"] == "LinearRegression"
    with pytest.raises(ValueError, match="Unknown model alias"):
        create_forecast_model(forecast_case, "not-a-model")


@pytest.mark.unit
def test_forecast_factory_forwards_and_isolates_transforms(
    forecast_case: ForecastingUseCase,
) -> None:
    params = {
        "freq": "10min",
        "lags": [1, 12],
        "date_features": ["hour"],
        "lag_transforms": {1: [RollingMean(window_size=4)]},
        "target_transforms": [LocalStandardScaler()],
    }
    case = replace(forecast_case, mlforecast_params=params)
    first, _ = create_forecast_model(case, "linreg")
    second, _ = create_forecast_model(case, "linreg")
    assert first.ts.lags == [1, 12]
    assert first.ts.date_features == ["hour"]
    assert isinstance(first.ts.lag_transforms[1][0], RollingMean)
    assert isinstance(first.ts.target_transforms[0], LocalStandardScaler)
    assert first.ts.lag_transforms[1][0] is not params["lag_transforms"][1][0]
    assert first.ts.target_transforms[0] is not second.ts.target_transforms[0]
    assert not hasattr(params["target_transforms"][0], "scaler_")


@pytest.mark.unit
def test_forecast_factory_accepts_absent_optional_features(
    forecast_case: ForecastingUseCase,
) -> None:
    case = replace(
        forecast_case,
        mlforecast_params={"freq": "10min", "lags": None, "date_features": None},
    )
    model, _ = create_forecast_model(case, "linreg")
    assert model.ts.lags == []
    assert model.ts.date_features == []


@pytest.mark.unit
def test_forecast_factory_accepts_iterable_lags_and_callable_date_features(
    forecast_case: ForecastingUseCase,
) -> None:
    def hour_feature(dates: pd.DatetimeIndex) -> pd.Index:
        return dates.hour

    case = replace(
        forecast_case,
        mlforecast_params={
            "freq": "10min",
            "lags": iter([1, 12]),
            "date_features": iter([hour_feature]),
        },
    )
    first, _ = create_forecast_model(case, "linreg")
    second, _ = create_forecast_model(case, "linreg")
    assert first.ts.lags == second.ts.lags == [1, 12]
    assert first.ts.date_features == [hour_feature]
