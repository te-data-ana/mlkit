import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Literal
from unittest.mock import Mock

import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from mlkit.classification.threshold import select_f1_threshold
from mlkit.config.schemas import (
    FeatureSelectionConfig,
    ModelConfig,
    TargetTransformConfig,
    TrainingConfig,
)
from mlkit.training import TrainingResult, model_training, train_model
from mlkit.use_cases import UseCase


def assert_training_result(result) -> None:
    assert isinstance(result, TrainingResult)
    assert isinstance(result.trained_pipeline, Pipeline)

    assert result.metrics
    assert result.feature_names_in
    assert result.feature_names_out

    metrics = result.metrics
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["brier_score"] <= 1
    assert metrics["fit_time_sec"] >= 0


@pytest.mark.integration
def test_regressor_training_uses_continuous_targets(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    rows = (
        regression_data_factory(20)
        .sample(frac=1, random_state=5)
        .reset_index(drop=True)
    )
    config = TrainingConfig(
        model=ModelConfig("rf", {"n_estimators": 5}),
        feature_selection=FeatureSelectionConfig(enabled=True, n_repeats=2),
    )
    result = train_model(
        regression_use_case, config, rows.iloc[:12], rows.iloc[12:16], rows.iloc[16:]
    )
    assert set(result.metrics) >= {"mae", "rmse", "r2"}
    assert result.threshold is None
    assert result.calibration_figure is None
    assert result.feature_selection is not None
    assert result.fold_importances is not None
    assert result.fold_importances[0].scorer == "neg_mean_absolute_error"

    rows.loc[:11, "target"] = 3.25
    constant_result = train_model(
        regression_use_case,
        TrainingConfig(model=ModelConfig("dummy", {})),
        rows.iloc[:12],
        rows.iloc[12:16],
        rows.iloc[16:],
    )
    predictions = constant_result.trained_pipeline.predict(
        rows.iloc[16:].loc[:, list(regression_use_case.feature_columns)]
    )
    assert predictions.tolist() == pytest.approx([3.25] * 4)


@pytest.mark.integration
def test_transformed_regressor_selection_and_original_scale_metrics(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    rows = regression_data_factory(24)
    config = TrainingConfig(
        model=ModelConfig("rf", {"n_estimators": 5}),
        target_transform=TargetTransformConfig(name="log1p"),
        feature_selection=FeatureSelectionConfig(
            enabled=True, threshold=-1, n_repeats=1
        ),
    )
    result = train_model(
        use_case=regression_use_case,
        config=config,
        fit_df=rows.iloc[:16],
        validation_df=rows.iloc[16:20],
        test_df=rows.iloc[20:],
    )
    predictions = result.trained_pipeline.predict(
        rows.iloc[20:].loc[:, list(regression_use_case.feature_columns)]
    )
    assert result.feature_selection is not None
    assert result.metrics["mae"] == pytest.approx(
        round(mean_absolute_error(rows.iloc[20:]["target"], predictions), 2)
    )


@pytest.mark.integration
@pytest.mark.parametrize("method", ["none", "sigmoid"])
def test_training_refits_selected_features(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    sample_training_df: pd.DataFrame,
    method: str,
) -> None:
    config = replace(
        config_factory(model_alias="dt"),
        feature_selection=FeatureSelectionConfig(
            enabled=True, threshold=-1.0, n_repeats=1
        ),
    )
    data = pd.concat([sample_training_df] * 8, ignore_index=True)
    data["reference_date"] = pd.date_range("2026-01-01", periods=len(data))
    result = train_model(
        use_case=binary_use_case,
        config=config,
        fit_df=data.iloc[:60],
        validation_df=data.iloc[60:70],
        test_df=data.iloc[70:],
        calibration_method=method,
        model_params_override={"max_depth": 2},
    )
    assert result.feature_selection is not None
    assert result.feature_names_out == list(result.feature_selection.selected)
    assert result.model_config["max_depth"] == 2
    assert len(result.fold_importances or []) == (1 if method == "none" else 3)
    assert result.trained_pipeline.predict_proba(
        data.iloc[70:].loc[:, list(binary_use_case.feature_columns)]
    ).shape == (10, 2)


@pytest.mark.integration
@pytest.mark.parametrize("classifier", ["lr", "dt", "rf", "hgb"])
def test_train_returns_valid_result_for_supported_classifier(
    binary_use_case: UseCase,
    classifier: Literal["lr", "dt", "rf", "hgb"],
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    cfg = config_factory(model_alias=classifier)
    train_df = temporal_sample_training_df.iloc[:6]
    test_df = temporal_sample_training_df.iloc[6:]
    result = train_model(
        config=cfg,
        fit_df=train_df.iloc[:4],
        validation_df=train_df.iloc[4:],
        test_df=test_df,
        use_case=binary_use_case,
    )

    assert_training_result(result)

    assert len(result.feature_names_out) > len(result.feature_names_in)
    log_messages = [
        "Prepared training data:",
        "Starting fit for model",
        "Model pipeline fit completed",
        "Selecting decision threshold",
        "Selected decision threshold",
        "Prediction on test set completed",
        "Evaluating model on test data",
        "Evaluation metrics:",
        "Prepared calibration reliability diagram",
    ]
    log_positions = [caplog.text.index(message) for message in log_messages]
    assert log_positions == sorted(log_positions)

    X = temporal_sample_training_df.iloc[:6].loc[
        :, list(binary_use_case.feature_columns)
    ]

    predictions = result.trained_pipeline.predict(X)
    assert len(predictions) == len(X)
    assert set(predictions).issubset({0, 1})

    probas = result.trained_pipeline.predict_proba(X)
    assert probas.shape[0] == len(X)
    assert probas.shape[1] == 2
    assert ((probas >= 0) & (probas <= 1)).all()


@pytest.mark.unit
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


@pytest.mark.integration
def test_train_returns_reproducible_metrics_for_same_input(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
) -> None:
    cfg = config_factory(model_alias="dt")

    # Train twice with identical inputs to verify deterministic results.
    train_df = temporal_sample_training_df.iloc[:6]
    test_df = temporal_sample_training_df.iloc[6:]
    result1 = train_model(
        config=cfg,
        fit_df=train_df.iloc[:4],
        validation_df=train_df.iloc[4:],
        test_df=test_df,
        use_case=binary_use_case,
    )
    result2 = train_model(
        config=cfg,
        fit_df=train_df.iloc[:4],
        validation_df=train_df.iloc[4:],
        test_df=test_df,
        use_case=binary_use_case,
    )

    assert result1.metrics["roc_auc"] == result2.metrics["roc_auc"]
    assert result1.metrics["accuracy"] == result2.metrics["accuracy"]


@pytest.mark.integration
def test_train_uses_override_and_declared_feature_columns(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    sample_training_df: pd.DataFrame,
) -> None:
    cfg = config_factory(model_alias="dt")
    dated_df = sample_training_df.copy()
    dated_df["reference_date"] = pd.date_range("2026-01-01", periods=len(dated_df))
    dated_df["customer_id"] = range(len(dated_df))

    result = train_model(
        config=cfg,
        fit_df=dated_df.iloc[:5],
        validation_df=dated_df.iloc[5:7],
        test_df=dated_df.iloc[7:],
        use_case=binary_use_case,
        model_params_override={"max_depth": 2},
    )

    assert result.model_config["max_depth"] == 2
    assert result.feature_names_in == list(binary_use_case.feature_columns)
    assert "reference_date" not in result.feature_names_in
    assert "customer_id" not in result.feature_names_in


@pytest.mark.unit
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


@pytest.mark.integration
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_train_fits_time_aware_calibrated_classifier(
    binary_use_case: UseCase,
    method: str,
    config_factory: Callable[..., TrainingConfig],
    sample_training_df: pd.DataFrame,
) -> None:
    cfg = config_factory(model_alias="rf")
    cfg.model.model_params = {"n_estimators": 5}
    train_df = pd.concat([sample_training_df] * 8, ignore_index=True)
    train_df["reference_date"] = pd.date_range(
        "2026-01-01",
        periods=len(train_df),
    )

    result = train_model(
        config=cfg,
        fit_df=train_df.iloc[:70],
        validation_df=train_df.iloc[70:],
        test_df=sample_training_df.copy(),
        use_case=binary_use_case,
        calibration_method=method,
        n_jobs=2,
    )

    assert isinstance(result.trained_pipeline, CalibratedClassifierCV)
    assert result.trained_pipeline.n_jobs == 2
    assert (
        result.trained_pipeline.calibrated_classifiers_[0]
        .estimator.named_steps["model"]
        .n_jobs
        == 1
    )
    assert result.trained_pipeline.method == method
    assert 0 <= result.threshold <= 1
    assert 0 <= result.metrics["calibration_error"] <= 1


@pytest.mark.integration
def test_train_uses_job_budget_for_uncalibrated_classifier(
    binary_use_case: UseCase,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
) -> None:
    cfg = config_factory(model_alias="rf")
    train_df = temporal_sample_training_df.iloc[:6]
    test_df = temporal_sample_training_df.iloc[6:]

    result = train_model(
        config=cfg,
        fit_df=train_df.iloc[:4],
        validation_df=train_df.iloc[4:],
        test_df=test_df,
        use_case=binary_use_case,
        n_jobs=2,
    )

    classifier = result.trained_pipeline.named_steps["model"]
    assert classifier.n_jobs == 2
    assert result.model_config["n_jobs"] == 2


@pytest.mark.integration
def test_train_fits_once_and_selects_threshold_from_validation(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    config_factory: Callable[..., TrainingConfig],
    temporal_sample_training_df: pd.DataFrame,
) -> None:
    cfg = config_factory(model_alias="dt")
    train_df = temporal_sample_training_df.iloc[:6]
    test_df = temporal_sample_training_df.iloc[6:]
    fit_spy = Mock(wraps=model_training.fit_estimator)
    monkeypatch.setattr(model_training, "fit_estimator", fit_spy)

    result = train_model(
        config=cfg,
        fit_df=train_df.iloc[:4],
        validation_df=train_df.iloc[4:],
        test_df=test_df,
        use_case=binary_use_case,
    )

    validation_df = train_df.iloc[4:]
    X_validation = validation_df.loc[:, list(binary_use_case.feature_columns)]
    probabilities = result.trained_pipeline.predict_proba(X_validation)[:, 1]
    expected_threshold = select_f1_threshold(validation_df["label"], probabilities)

    fit_spy.assert_called_once()
    assert fit_spy.call_args.kwargs["train_df"].equals(train_df.iloc[:4])
    assert result.threshold == pytest.approx(expected_threshold)
    assert result.threshold_data == "validation split"
