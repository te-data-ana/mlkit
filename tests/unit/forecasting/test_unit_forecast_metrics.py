"""Test forecasting metric calculations."""

import pytest

from mlkit.forecasting.metrics import evaluate_forecast


def test_evaluate_forecast_calculates_point_metrics_and_mase() -> None:
    evaluation = evaluate_forecast(
        y_true=[0.0, 0.0],
        predictions=[1.234567, 1.234567],
        mase_scale=[3.0, 3.0],
    )

    assert evaluation.mae == pytest.approx(1.23)
    assert evaluation.rmse == pytest.approx(1.23)
    assert evaluation.mean_error == pytest.approx(1.23457)
    assert evaluation.mase == pytest.approx(0.41152)


def test_evaluate_forecast_mase_is_none_for_zero_scale_and_rejects_mismatch() -> None:
    evaluation = evaluate_forecast(
        y_true=[1.0],
        predictions=[2.0],
        mase_scale=[0.0],
    )
    assert evaluation.mean_error == pytest.approx(1.0)
    assert evaluation.mase is None

    with pytest.raises(ValueError, match="match forecast rows"):
        evaluate_forecast(
            y_true=[1.0, 2.0],
            predictions=[1.5, 2.5],
            mase_scale=[1.0],
        )
