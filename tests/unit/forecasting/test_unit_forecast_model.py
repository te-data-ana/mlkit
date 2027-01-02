"""Test forecasting model behavior."""

import pytest
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import LocalStandardScaler

from mlkit.config.forecasting import ForecastFeatures, FourierSpec
from mlkit.forecasting.model import create_forecast_model
from mlkit.use_cases import ForecastingUseCase


def test_fourier_and_generated_forecast_names_must_not_collide(
    forecast_case: ForecastingUseCase,
) -> None:
    with pytest.raises(ValueError, match="collide"):
        create_forecast_model(
            use_case=forecast_case,
            model_alias="linreg",
            features=ForecastFeatures(
                date_features=["sin1_12"],
                fourier=[FourierSpec(season_length=12, k=1)],
            ),
        )


def test_forecast_factory_uses_regression_catalog(
    forecast_case: ForecastingUseCase, forecast_features: ForecastFeatures
) -> None:
    model, config = create_forecast_model(
        use_case=forecast_case,
        model_alias="linreg",
        features=forecast_features,
    )
    assert model.freq == forecast_case.frequency
    assert config["model_alias"] == "linreg"
    assert config["model_name"] == "LinearRegression"
    with pytest.raises(ValueError, match="Unknown model alias"):
        create_forecast_model(
            use_case=forecast_case,
            model_alias="not-a-model",
            features=forecast_features,
        )


def test_forecast_factory_forwards_and_isolates_transforms(
    forecast_case: ForecastingUseCase,
) -> None:
    features = ForecastFeatures.model_validate(
        {
            "lags": [1, 12],
            "date_features": ["hour"],
            "lag_transforms": {
                "RollingMean": [{"lags": [1, 12], "grid": {"window_size": [4, 6]}}]
            },
            "target_transforms": [{"name": "LocalStandardScaler"}],
        }
    )
    first, _ = create_forecast_model(
        use_case=forecast_case, model_alias="linreg", features=features
    )
    second, _ = create_forecast_model(
        use_case=forecast_case, model_alias="linreg", features=features
    )
    assert first.ts.lags == [1, 12]
    assert first.ts.date_features == ["hour"]
    assert [t.window_size for t in first.ts.lag_transforms[1]] == [4, 6]
    assert isinstance(first.ts.lag_transforms[1][0], RollingMean)
    assert isinstance(first.ts.target_transforms[0], LocalStandardScaler)
    assert first.ts.lag_transforms[1][0] is not first.ts.lag_transforms[12][0]
    assert first.ts.lag_transforms[1][0] is not second.ts.lag_transforms[1][0]
    assert first.ts.target_transforms[0] is not second.ts.target_transforms[0]


def test_forecast_factory_applies_estimator_and_feature_thread_budgets(
    forecast_case: ForecastingUseCase,
    forecast_features: ForecastFeatures,
) -> None:
    model, _ = create_forecast_model(
        use_case=forecast_case,
        model_alias="linreg",
        features=forecast_features,
        n_jobs=2,
        num_threads=3,
    )

    assert model.models["forecast"].n_jobs == 2
    assert model.ts.num_threads == 3


def test_forecast_factory_accepts_absent_optional_features(
    forecast_case: ForecastingUseCase,
) -> None:
    model, _ = create_forecast_model(
        use_case=forecast_case,
        model_alias="linreg",
        features=ForecastFeatures(),
    )
    assert model.ts.lags == []
    assert model.ts.date_features == []


@pytest.mark.parametrize("num_threads", [0, -1, True])
def test_forecast_factory_rejects_invalid_feature_thread_counts(
    forecast_case: ForecastingUseCase,
    num_threads: int,
) -> None:
    with pytest.raises(ValueError, match="num_threads"):
        create_forecast_model(
            use_case=forecast_case,
            model_alias="linreg",
            features=ForecastFeatures(),
            num_threads=num_threads,
        )
