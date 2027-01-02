"""Test model training utilities."""

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator
from sklearn.svm import SVC, LinearSVC

from mlkit.config.schemas import (
    TrainingConfig,
)
from mlkit.training import model_training, train_model
from mlkit.training.model_training import fit_estimator
from mlkit.use_cases import UseCase
from tests.support.cases import SIGNAL_USE_CASE


@pytest.mark.parametrize("classifier", [LinearSVC(), SVC(kernel="rbf")])
def test_uncalibrated_svm_is_rejected(classifier: LinearSVC | SVC) -> None:
    train_df = pd.DataFrame(
        {
            "signal": np.arange(8, dtype=float),
            "target": [0, 1] * 4,
            "reference_date": pd.date_range("2026-01-01", periods=8),
        }
    )

    with pytest.raises(ValueError, match="set calibration_method"):
        fit_estimator(
            estimator=classifier,
            train_df=train_df,
            use_case=SIGNAL_USE_CASE,
            method="none",
        )


def test_train_rejects_unknown_classifier(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
) -> None:

    cfg = config_factory(model_alias="invalid")

    with pytest.raises(ValueError, match="Unknown model alias"):
        train_df = temporal_sample_training_df.iloc[:6]
        test_df = temporal_sample_training_df.iloc[6:]
        train_model(
            config=cfg,
            fit_df=train_df.iloc[:4],
            validation_df=train_df.iloc[4:],
            test_df=test_df,
            use_case=binary_use_case,
        )


def test_train_rejects_missing_use_case_feature(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    sample_training_df: pd.DataFrame,
) -> None:
    cfg = config_factory(model_alias="dt")
    train_df = sample_training_df.drop(columns="age")

    with pytest.raises(
        ValueError,
        match="Training data is missing required use-case feature columns: age",
    ):
        train_model(
            config=cfg,
            fit_df=train_df.iloc[:5],
            validation_df=train_df.iloc[5:7],
            test_df=train_df.iloc[7:],
            use_case=binary_use_case,
        )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"calibration_method": "invalid"}, "Calibration method"),
        ({"n_jobs": 0}, "n_jobs"),
        ({"model_params_override": {"random_state": 7}}, "random_state"),
    ],
)
def test_train_rejects_invalid_execution_options(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    sample_training_df: pd.DataFrame,
    options: dict,
    message: str,
) -> None:
    config = config_factory()
    with pytest.raises(ValueError, match=message):
        train_model(
            use_case=binary_use_case,
            config=config,
            fit_df=sample_training_df,
            validation_df=sample_training_df,
            test_df=sample_training_df,
            **options,
        )


def test_fit_estimator_rejects_missing_target(
    binary_use_case: UseCase,
) -> None:
    with pytest.raises(ValueError, match="target column"):
        fit_estimator(
            estimator=MagicMock(),
            train_df=pd.DataFrame({"age": [1]}),
            use_case=binary_use_case,
        )


def test_fit_estimator_fits_regression_without_calibration(
    regression_use_case: UseCase,
) -> None:
    class Regressor(BaseEstimator):
        def fit(self, X, y):
            self.fitted = True
            return self

    estimator = Regressor()
    frame = pd.DataFrame(
        {
            "amount": [1.0, 2.0],
            "cycle": [1.0, 2.0],
            "target": [2.0, 4.0],
        }
    )
    fitted = fit_estimator(
        estimator=estimator,
        train_df=frame,
        use_case=replace(regression_use_case),
        method="none",
    )

    assert fitted is estimator
    assert estimator.fitted


def test_train_model_returns_binary_training_result(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    sample_training_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FittedModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
            positive = np.linspace(0.2, 0.8, len(frame))
            return np.column_stack((1 - positive, positive))

    fitted = FittedModel()
    preprocessor = SimpleNamespace(
        get_feature_names_out=lambda: np.array(["age", "tenure"])
    )
    fitted.named_steps = {"preprocessor": preprocessor}

    monkeypatch.setattr(
        model_training,
        "create_model",
        lambda **kwargs: (object(), {"model_alias": "lr", "random_state": 42}),
    )
    monkeypatch.setattr(
        model_training,
        "build_model_pipeline",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        model_training,
        "fit_estimator",
        lambda **kwargs: fitted,
    )
    monkeypatch.setattr(
        model_training,
        "select_f1_threshold",
        lambda **kwargs: 0.55,
    )
    monkeypatch.setattr(
        model_training,
        "evaluate_model",
        lambda **kwargs: SimpleNamespace(
            mae=None,
            accuracy=0.8,
            fit_time_sec=1.0,
            pred_time_sec=0.5,
        ),
    )
    figure = Figure()
    monkeypatch.setattr(
        model_training,
        "reliability_diagram",
        lambda *args, **kwargs: figure,
    )

    train_df = sample_training_df.iloc[:12].copy()
    validation_df = sample_training_df.iloc[12:16].copy()
    test_df = sample_training_df.iloc[16:].copy()
    result = train_model(
        use_case=binary_use_case,
        config=config_factory(),
        fit_df=train_df,
        validation_df=validation_df,
        test_df=test_df,
    )

    assert result.threshold == 0.55
    assert result.threshold_data == "validation split"
    assert result.feature_names_in == list(binary_use_case.feature_columns)
    assert result.feature_names_out == ["age", "tenure"]
    assert result.calibration_figure is figure
