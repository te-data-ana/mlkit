"""Tests for forecast model construction."""

import pytest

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
