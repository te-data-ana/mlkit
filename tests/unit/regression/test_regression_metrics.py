import numpy as np
import pytest

from mlkit.evaluation.metrics import evaluate_model


@pytest.mark.unit
def test_evaluate_model_regression() -> None:
    result = evaluate_model(
        y_true=[1.0, 3.0], predictions=[-1.0, 5.0], task="regression"
    )
    assert result.mae == pytest.approx(2.0)
    assert result.rmse == pytest.approx(np.sqrt(4.0))
    assert result.r2 == pytest.approx(-3.0)
    with pytest.raises(ValueError):
        evaluate_model(y_true=[1.0, 1.0], predictions=[0.0, 2.0], task="regression")
