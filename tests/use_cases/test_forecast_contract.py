"""Tests for forecast contracts and discovery."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Annotated, Any

import pandas as pd
import pytest
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from mlkit.use_cases import ForecastingUseCase, FourierSpec, registry
from mlkit.use_cases.forecasting import ForecastTargetType


class WeatherFeatures(BaseModel):
    temperature: float
    clouds: Annotated[float, Field(ge=0, le=100)]

    @model_validator(mode="before")
    @classmethod
    def reject_unavailable_weather(cls, values: Any) -> Any:
        if values.get("clouds") == 13:
            raise ValueError("unavailable weather")
        return values

    @field_validator("clouds")
    @classmethod
    def reject_invalid_clouds(cls, value: float) -> float:
        if value == 19:
            raise ValueError("invalid cloud value")
        return value

    @model_validator(mode="after")
    def validate_combination(self) -> "WeatherFeatures":
        if self.temperature > self.clouds:
            raise ValueError("invalid weather combination")
        return self


@pytest.mark.unit
@pytest.mark.parametrize(
    ("period", "order"), [(0, 1), (12, 0), (12, 6), (12, True), (12.0, 1)]
)
def test_invalid_fourier_spec(period: int, order: int) -> None:
    with pytest.raises(ValueError, match="Fourier"):
        FourierSpec(period, order)


@pytest.mark.unit
def test_fourier_contract_rejects_repeated_harmonics_and_input_collisions(
    forecast_case: ForecastingUseCase,
) -> None:
    class Collision(BaseModel):
        sin1_12: float

    with pytest.raises(ValueError, match="duplicate harmonics"):
        replace(forecast_case, fourier=(FourierSpec(12, 1), FourierSpec(24, 2)))
    with pytest.raises(ValueError, match="collide"):
        replace(
            forecast_case, dynamic_features=Collision, fourier=(FourierSpec(12, 1),)
        )
    with pytest.raises(TypeError, match="tuple"):
        replace(forecast_case, fourier=[FourierSpec(12, 1)])


@pytest.mark.unit
def test_dynamic_schema_validates_history_and_future(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    case = replace(forecast_case, dynamic_features=WeatherFeatures)
    history = history_df.loc[history_df.zone.eq("a")].assign(
        temperature=10.0, clouds=20.0
    )
    assert case.dynamic_feature_columns == ("temperature", "clouds")
    assert case.validate(history)["clouds"].eq(20).all()
    cutoff = history.time.max()
    future = pd.DataFrame(
        {
            "zone": "a",
            "time": pd.date_range(
                cutoff + pd.Timedelta("10min"), periods=6, freq="10min"
            ),
            "temperature": 10.0,
            "clouds": 20.0,
        }
    )
    assert len(case.validate_future(future, series_ids=("a",), cutoff=cutoff)) == 6
    with pytest.raises(ValidationError, match="less than or equal to 100"):
        case.validate(history.assign(clouds=101))
    with pytest.raises(ValidationError, match="less than or equal to 100"):
        case.validate_future(
            future.assign(clouds=101), series_ids=("a",), cutoff=cutoff
        )
    with pytest.raises(ValidationError, match="invalid weather combination"):
        case.validate(history.assign(temperature=30))


@pytest.mark.unit
def test_partial_dynamic_validation_preserves_missing_and_reports_other_errors(
    forecast_case: ForecastingUseCase,
) -> None:
    case = replace(forecast_case, dynamic_features=WeatherFeatures)
    frame = pd.DataFrame({"temperature": [None], "clouds": [20.0]})
    pd.testing.assert_frame_equal(
        case.validate_dynamic_features(frame, allow_missing=True), frame
    )
    with pytest.raises(ValidationError) as exc:
        case.validate_dynamic_features(frame.assign(clouds=101.0), allow_missing=True)
    assert [error["loc"] for error in exc.value.errors()] == [(0, "clouds")]
    with pytest.raises(ValidationError, match="unavailable weather"):
        case.validate_dynamic_features(frame.assign(clouds=13.0), allow_missing=True)
    with pytest.raises(ValidationError, match="invalid cloud value"):
        case.validate_dynamic_features(frame.assign(clouds=19.0), allow_missing=True)


@pytest.mark.unit
def test_partial_validation_preserves_before_model_field_errors(
    forecast_case: ForecastingUseCase,
) -> None:
    class Schema(BaseModel):
        temperature: float

        @model_validator(mode="before")
        @classmethod
        def check_input(cls, values: Any) -> Any:
            if values["temperature"] is None:
                raise ValidationError.from_exception_data(
                    "Schema",
                    [
                        {
                            "type": "value_error",
                            "loc": ("temperature",),
                            "input": None,
                            "ctx": {
                                "error": ValueError("model rejected missing value")
                            },
                        }
                    ],
                )
            return values

    case = replace(forecast_case, dynamic_features=Schema)
    with pytest.raises(ValidationError, match="model rejected missing value"):
        case.validate_dynamic_features(
            pd.DataFrame({"temperature": [None]}), allow_missing=True
        )


@pytest.mark.unit
def test_dynamic_schema_error_reports_original_chunk_position(
    forecast_case: ForecastingUseCase,
) -> None:
    case = replace(forecast_case, dynamic_features=WeatherFeatures)
    frame = pd.DataFrame({"temperature": [10.0] * 10_001, "clouds": [20.0] * 10_001})
    frame.loc[10_000, "clouds"] = 101.0
    with pytest.raises(ValidationError) as exc:
        case.validate_dynamic_features(frame, allow_missing=True)
    assert exc.value.errors()[0]["loc"] == (10_000, "clouds")


@pytest.mark.unit
def test_invalid_dynamic_feature_schema(forecast_case: ForecastingUseCase) -> None:
    class NonNumeric(BaseModel):
        weather: str

    class Collision(BaseModel):
        target: float

    class OptionalField(BaseModel):
        weather: float = 1.0

    class SerializationAlias(BaseModel):
        weather: float = Field(serialization_alias="wx")

    for schema in (NonNumeric, Collision, OptionalField, SerializationAlias, BaseModel):
        with pytest.raises(ValueError):
            replace(forecast_case, dynamic_features=schema)
    with pytest.raises(TypeError):
        replace(forecast_case, dynamic_features=("weather",))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("target_type", "value", "valid"),
    [
        ("continuous", -1.5, True),
        ("continuous", 0.0, True),
        ("nonnegative_continuous", -1.0, False),
        ("nonnegative_continuous", 0.5, True),
        ("count", -1, False),
        ("count", 0, True),
        ("count", 1.0, True),
        ("count", 1.5, False),
    ],
)
def test_target_type_validates_observed_values(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    target_type: ForecastTargetType,
    value: float,
    valid: bool,
) -> None:
    case = replace(forecast_case, target_type=target_type)
    history = history_df.assign(target=value)
    if valid:
        assert case.validate(history)["target"].eq(value).all()
    else:
        with pytest.raises(ValueError):
            case.validate(history)


@pytest.mark.unit
@pytest.mark.parametrize("target_type", ["invalid", "", None, 1, True])
def test_invalid_target_type(
    forecast_case: ForecastingUseCase, target_type: object
) -> None:
    with pytest.raises((TypeError, ValueError), match="target"):
        replace(forecast_case, target_type=target_type)


@pytest.mark.unit
@pytest.mark.parametrize(
    "target_type", ["continuous", "nonnegative_continuous", "count"]
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_target_types_reject_nonfinite_history(
    forecast_case: ForecastingUseCase,
    history_df: pd.DataFrame,
    target_type: ForecastTargetType,
    value: float,
) -> None:
    with pytest.raises(ValueError):
        replace(forecast_case, target_type=target_type).validate(
            history_df.assign(target=value)
        )


@pytest.mark.unit
def test_history_validation_rejects_gaps_and_unexpected_features(
    forecast_case: ForecastingUseCase, history_df: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="gap"):
        forecast_case.validate(history_df.drop(index=5))
    with pytest.raises(ValueError, match="exactly"):
        forecast_case.validate(history_df.assign(weather=1))
    with pytest.raises(ValueError, match="duplicate"):
        forecast_case.validate(pd.concat([history_df, history_df.iloc[[0]]]))
    with pytest.raises(ValueError, match="timezone-naive"):
        forecast_case.validate(
            history_df.assign(time=history_df["time"].dt.tz_localize("UTC"))
        )
    with pytest.raises(ValueError, match="finite"):
        forecast_case.validate(history_df.assign(target=float("inf")))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("frequency", "horizon"),
    [("invalid", 6), ("10min", 0), ("10min", True), ("-10min", 6)],
)
def test_invalid_forecast_contract(frequency: str, horizon: int) -> None:
    with pytest.raises(ValueError):
        ForecastingUseCase(
            name="sample",
            description=None,
            series_column="zone",
            time_column="time",
            target_column="target",
            frequency=frequency,
            horizon=horizon,
        )


@pytest.mark.unit
def test_forecast_registry_discovers_independently(
    monkeypatch: pytest.MonkeyPatch, forecast_case: ForecastingUseCase
) -> None:
    calls = []

    def entry_points(*, group: str) -> list[SimpleNamespace]:
        calls.append(group)
        return [SimpleNamespace(load=lambda: forecast_case)]

    monkeypatch.setattr(registry, "_FORECAST_CASES", {})
    monkeypatch.setattr(registry, "_FORECAST_DISCOVERED", False)
    monkeypatch.setattr(registry, "entry_points", entry_points)
    assert registry.get_forecasting_use_case("sample") is forecast_case
    assert registry.get_forecasting_use_case("sample") is forecast_case
    assert calls == ["mlkit.forecasting_use_cases"]
    with pytest.raises(ValueError, match="already registered"):
        registry.register_forecasting_use_case(forecast_case)
    with pytest.raises(ValueError, match="Unknown forecasting"):
        registry.get_forecasting_use_case("missing")
