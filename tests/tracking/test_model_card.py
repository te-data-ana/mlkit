from dataclasses import replace
from types import SimpleNamespace

import pytest

from mlkit.config.schemas import ModelConfig, TargetTransformConfig, TrainingConfig
from mlkit.tracking.model_card import ModelCardBuilder, ModelCardContext


@pytest.mark.unit
def test_model_card_renders_training_facts(binary_use_case, config_factory) -> None:
    result = SimpleNamespace(
        metrics={
            key: 0.8
            for key in (
                "roc_auc",
                "pr_auc",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "brier_score",
                "calibration_error",
            )
        },
        model_config={"model_name": "LogisticRegression"},
        feature_names_out=["feature_a", "feature_b"],
        threshold=0.42,
        threshold_data="validation split",
        early_stopping=None,
    )
    context = ModelCardContext(
        use_case=binary_use_case,
        result=result,
        split_metadata={"split_strategy": "temporal", "split_fit_rows": 80},
        run_id="run-1",
        run_name="example",
        run_start="2026-01-01",
        model_uri="models:/m-1",
        model_name="example-model",
        model_version=None,
        promotion_decision={},
    )
    card = ModelCardBuilder().build(config=config_factory(), context=context)
    assert "## Evaluation on out-of-time test set" in card
    assert "| Fitting Cohort Records | 80 |" in card
    assert "- feature_a" in card
    assert "| Optimal Class Threshold | 0.420000 |" in card
    assert "| Model Version | Not registered |" in card
    assert "MLflow Run End" not in card
    assert "## Target Transformation" not in card
    result.early_stopping = {
        "enabled": True,
        "fits": [
            {
                "stopping_rounds": 50,
                "n_estimators_cap": 100,
                "stopping_metric": "binary_logloss",
                "best_iteration": 12,
                "refit_iterations": 11,
            },
            {
                "stopping_rounds": 50,
                "n_estimators_cap": 100,
                "stopping_metric": "binary_logloss",
                "best_iteration": 15,
                "refit_iterations": 15,
            },
        ],
    }
    stopping_card = ModelCardBuilder().build(config=config_factory(), context=context)
    assert "| Estimator Cap | 100 |" in stopping_card
    assert "| Selected Iterations | 12, 15 |" in stopping_card
    assert "| Fitted Iterations | 11, 15 |" in stopping_card

    decision = {
        "candidate_score": 0.9,
        "champion_score": None,
        "score_delta": None,
        "min_delta": 0.005,
        "promote": True,
        "reason": "No champion",
    }
    random_context = replace(
        context,
        split_metadata={"split_strategy": "stratified_random"},
        promotion_decision=decision,
    )
    card = ModelCardBuilder().build(config=config_factory(), context=random_context)
    assert "random stratified test set" in card
    assert "| Champion Weighted Score | N/A |" in card
    assert "No champion" in card


@pytest.mark.unit
def test_multiclass_card_describes_argmax(multiclass_use_case, config_factory) -> None:
    result = SimpleNamespace(
        metrics={
            name: 0.8
            for name in (
                "roc_auc",
                "pr_auc",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "brier_score",
                "calibration_error",
            )
        },
        model_config={"model_name": "LogisticRegression"},
        feature_names_out=["feature"],
        threshold=None,
        threshold_data="N/A",
        early_stopping=None,
    )
    context = ModelCardContext(
        use_case=multiclass_use_case,
        result=result,
        split_metadata={"split_strategy": "stratified_random"},
        run_id="run",
        run_name="example",
        run_start="2026-01-01",
        model_uri="models:/m-1",
        model_name="example",
        model_version=1,
        promotion_decision={},
    )
    card = ModelCardBuilder().build(config=config_factory(), context=context)
    assert "| Class Selection Strategy | argmax |" in card
    assert "| Optimal Class Threshold | N/A |" in card
    assert "class with the highest probability" in card


@pytest.mark.unit
def test_target_transform_card_escapes_custom_paths(regression_use_case) -> None:
    config = TrainingConfig(
        model=ModelConfig("dummy", {}),
        target_transform=TargetTransformConfig(
            name="custom", forward="a|b\n:forward", inverse="c<d:inverse"
        ),
    )
    result = SimpleNamespace(
        metrics={"mae": 1.0, "rmse": 1.0, "r2": 0.5},
        model_config={"model_name": "DummyRegressor"},
        feature_names_out=["feature"],
        threshold=None,
        threshold_data="N/A",
        early_stopping=None,
    )
    context = ModelCardContext(
        use_case=regression_use_case,
        result=result,
        split_metadata={"split_strategy": "random"},
        run_id="run",
        run_name="example",
        run_start="2026-01-01",
        model_uri="models:/m-1",
        model_name="example-model",
        model_version=None,
        promotion_decision={},
    )
    card = ModelCardBuilder().build(config=config, context=context)
    assert "| Forward Function | a&#124;b :forward |" in card
    assert "| Inverse Function | c&lt;d:inverse |" in card
