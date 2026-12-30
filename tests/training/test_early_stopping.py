from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor
from matplotlib import pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from mlkit.config.schemas import (
    EarlyStoppingConfig,
    FeatureSelectionConfig,
    ModelConfig,
    TargetTransformConfig,
    TrainingConfig,
)
from mlkit.config.tuning import TuningConfig
from mlkit.evaluation import permutation_feature_importance, shap_beeswarm
from mlkit.models import IdentityFeatureBuilder, build_model_pipeline
from mlkit.training import early_stopping
from mlkit.training.cross_validation import make_cv_splits
from mlkit.training.early_stopping import stopping_metadata, with_early_stopping
from mlkit.training.features import FeatureSelection, build_selected_pipeline
from mlkit.training.model_training import fit_estimator, train_model
from mlkit.training.tuning import optimize_hyperparameters
from mlkit.use_cases import UseCase


class RecordingFeatures(TransformerMixin, BaseEstimator):
    seen: ClassVar[list[set[int]]] = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> "RecordingFeatures":
        self.seen.append(set(X.index))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize("target_transform", ["none", "log1p"])
def test_regression_early_stopping_refits_and_serializes(
    regression_use_case: UseCase,
    tmp_path: Path,
    target_transform: str,
) -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["amount", "cycle"])
    y = pd.Series(rng.uniform(1, 3, size=len(X)))
    pipeline = build_model_pipeline(
        model=LGBMRegressor(n_estimators=80, n_jobs=1, verbosity=-1),
        feature_builder=IdentityFeatureBuilder(),
        target_transform=TargetTransformConfig(name=target_transform),
    )
    pipeline = with_early_stopping(
        pipeline=pipeline,
        use_case=regression_use_case,
        config=EarlyStoppingConfig(stopping_rounds=5),
        random_state=7,
    )
    fitted = clone(pipeline).fit(
        X, y, split_metadata=stopping_metadata(use_case=regression_use_case, data=X)
    )
    best = fitted.early_stopping_info_["best_iteration"]
    assert 1 <= best < 80
    estimator = fitted.named_steps["model"]
    if target_transform != "none":
        estimator = estimator.regressor_
    assert estimator.n_estimators == best
    assert fitted.early_stopping_info_["refit_iterations"] == estimator.n_estimators_
    assert clone(fitted).n_estimators_cap == 80
    path = tmp_path / "pipeline.joblib"
    joblib.dump(fitted, path)
    np.testing.assert_allclose(joblib.load(path).predict(X), fitted.predict(X))


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibration_splits_stopping_metadata_per_fold(
    binary_use_case: UseCase,
    temporal_sample_training_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    case = replace(
        binary_use_case, split_strategy="stratified_random", time_column=None
    )
    frame = pd.concat([temporal_sample_training_df] * 10, ignore_index=True)
    pipeline = build_model_pipeline(
        model=LGBMClassifier(n_estimators=20, n_jobs=1, verbosity=-1),
        feature_builder=case.build_feature_builder(),
    )
    pipeline = with_early_stopping(
        pipeline=pipeline,
        use_case=case,
        config=EarlyStoppingConfig(stopping_rounds=3),
        random_state=4,
    )
    seen: list[set[int]] = []
    original = early_stopping.make_early_stopping_split

    def observe(
        y: np.ndarray, metadata: pd.DataFrame, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        seen.append(set(metadata.index))
        return original(y, metadata, **kwargs)

    monkeypatch.setattr(early_stopping, "make_early_stopping_split", observe)
    result = fit_estimator(
        estimator=pipeline,
        train_df=frame,
        use_case=case,
        method=method,
        n_splits=2,
        n_jobs=1,
    )
    assert isinstance(result, CalibratedClassifierCV)
    assert len(seen) == 2 and seen[0].isdisjoint(seen[1])
    assert all(
        isinstance(fold.estimator, Pipeline) for fold in result.calibrated_classifiers_
    )
    assert all(
        fold.estimator.early_stopping_info_["best_iteration"] >= 1
        for fold in result.calibrated_classifiers_
    )
    assert result.predict_proba(frame.loc[:, list(case.feature_columns)]).shape == (
        len(frame),
        2,
    )


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize("strategy", ["temporal", "group_random"])
def test_calibration_keeps_inner_stopping_within_temporal_or_group_folds(
    binary_use_case: UseCase,
    temporal_sample_training_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    strategy: str,
) -> None:
    case = replace(
        binary_use_case,
        split_strategy=strategy,
        time_column="reference_date" if strategy == "temporal" else None,
        group_column="group" if strategy == "group_random" else None,
        metadata_fields={"customer_id": int, "group": int},
    )
    frame = pd.concat([temporal_sample_training_df] * 12, ignore_index=True)
    frame["label"] = np.arange(len(frame)) % 2
    frame["group"] = np.arange(len(frame)) // 2
    frame["reference_date"] = pd.date_range("2020-01-01", periods=60).repeat(2)
    expected = [
        set(frame.iloc[train].index)
        for train, _ in make_cv_splits(case, frame, n_splits=2, random_state=4)
    ]
    seen: list[set[int]] = []
    original = early_stopping.make_early_stopping_split

    def observe(
        y: np.ndarray, metadata: pd.DataFrame, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        train, stop = original(y, metadata, **kwargs)
        seen.append(set(metadata.index))
        if strategy == "temporal":
            assert (
                metadata.iloc[train]["reference_date"].max()
                < metadata.iloc[stop]["reference_date"].min()
            )
        else:
            assert set(metadata.iloc[train]["group"]).isdisjoint(
                metadata.iloc[stop]["group"]
            )
        return train, stop

    monkeypatch.setattr(early_stopping, "make_early_stopping_split", observe)
    pipeline = with_early_stopping(
        pipeline=build_model_pipeline(
            model=LGBMClassifier(n_estimators=10, n_jobs=1, verbosity=-1),
            feature_builder=case.build_feature_builder(),
        ),
        use_case=case,
        config=EarlyStoppingConfig(stopping_rounds=3),
        random_state=4,
    )
    fit_estimator(
        estimator=pipeline,
        train_df=frame,
        use_case=case,
        method="sigmoid",
        n_splits=2,
        random_state=4,
    )
    assert seen == expected


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
def test_parallel_calibration_preserves_fold_iterations(
    binary_use_case: UseCase,
    temporal_sample_training_df: pd.DataFrame,
) -> None:
    case = replace(
        binary_use_case, split_strategy="stratified_random", time_column=None
    )
    frame = pd.concat([temporal_sample_training_df] * 10, ignore_index=True)
    pipeline = with_early_stopping(
        pipeline=build_model_pipeline(
            model=LGBMClassifier(n_estimators=10, n_jobs=1, verbosity=-1),
            feature_builder=case.build_feature_builder(),
        ),
        use_case=case,
        config=EarlyStoppingConfig(stopping_rounds=3),
        random_state=4,
    )
    result = fit_estimator(
        estimator=pipeline,
        train_df=frame,
        use_case=case,
        method="sigmoid",
        n_splits=2,
        n_jobs=2,
    )
    assert len(result.calibrated_classifiers_) == 2
    assert all(
        1 <= fold.estimator.early_stopping_info_["best_iteration"] <= 10
        for fold in result.calibrated_classifiers_
    )


@pytest.mark.unit
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize(
    "params",
    [{"metric": "auc"}, {"boosting_type": "dart"}, {"early_stopping_round": 3}],
)
def test_early_stopping_rejects_conflicting_parameters(
    regression_use_case: UseCase, params: dict[str, Any]
) -> None:
    X = pd.DataFrame({"amount": range(40), "cycle": range(40)})
    pipeline = with_early_stopping(
        pipeline=build_model_pipeline(
            model=LGBMRegressor(n_jobs=1, **params),
            feature_builder=IdentityFeatureBuilder(),
        ),
        use_case=regression_use_case,
        config=EarlyStoppingConfig(),
        random_state=7,
    )
    with pytest.raises(ValueError, match="conflicts|dart"):
        pipeline.fit(
            X, np.arange(40), split_metadata=stopping_metadata(regression_use_case, X)
        )


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize("enabled", [True, False])
def test_training_uses_or_disables_early_stopping(
    binary_use_case: UseCase,
    temporal_sample_training_df: pd.DataFrame,
    enabled: bool,
) -> None:
    case = replace(
        binary_use_case, split_strategy="stratified_random", time_column=None
    )
    frame = pd.concat([temporal_sample_training_df] * 14, ignore_index=True)
    config = TrainingConfig(
        model=ModelConfig(
            model_alias="lgbm",
            model_params={"n_estimators": 20, "verbosity": -1},
            early_stopping=EarlyStoppingConfig(enabled=enabled, stopping_rounds=3),
        )
    )
    result = train_model(
        use_case=case,
        config=config,
        fit_df=frame.iloc[:100],
        validation_df=frame.iloc[100:120],
        test_df=frame.iloc[120:],
    )
    assert result.model_config["n_estimators"] == 20
    assert result.early_stopping["enabled"] is enabled
    if enabled:
        info = result.early_stopping["fits"][0]
        assert info["n_estimators_cap"] == 20
        assert (
            result.trained_pipeline.named_steps["model"].n_estimators
            == info["best_iteration"]
        )
    else:
        assert result.trained_pipeline.named_steps["model"].n_estimators == 20


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
def test_tuning_selects_iterations_inside_each_fold(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = TrainingConfig(
        model=ModelConfig(
            model_alias="lgbm",
            model_params={"n_estimators": 20, "verbosity": -1},
            early_stopping=EarlyStoppingConfig(stopping_rounds=3),
        ),
        tuning=TuningConfig(n_trials=1, n_splits=2, metric="mae"),
    )
    data = regression_data_factory(100)
    seen: list[set[int]] = []
    original = early_stopping.make_early_stopping_split

    def observe(
        y: np.ndarray, metadata: pd.DataFrame, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        seen.append(set(metadata.index))
        return original(y, metadata, **kwargs)

    monkeypatch.setattr(early_stopping, "make_early_stopping_split", observe)
    result = optimize_hyperparameters(
        use_case=regression_use_case,
        config=config,
        train_df=data,
    )
    assert len(result.early_stopping_best_iterations) == 2
    assert all(
        1 <= iteration <= 20 for iteration in result.early_stopping_best_iterations
    )
    assert "n_estimators" not in result.best_params
    assert len(seen) == 2 and seen[0].isdisjoint(seen[1])


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
def test_inner_preprocessing_excludes_stopping_rows(
    regression_use_case: UseCase,
) -> None:
    X = pd.DataFrame({"amount": np.arange(60), "cycle": np.arange(60)})
    y = np.arange(60, dtype=float)
    metadata = stopping_metadata(use_case=regression_use_case, data=X)
    train, stop = early_stopping.make_early_stopping_split(
        y=y,
        metadata=metadata,
        strategy="random",
        task="regression",
        target_classes=(),
        time_column=None,
        group_column=None,
        random_state=7,
    )
    RecordingFeatures.seen = []
    pipeline = with_early_stopping(
        pipeline=build_model_pipeline(
            model=LGBMRegressor(n_estimators=10, n_jobs=1, verbosity=-1),
            feature_builder=RecordingFeatures(),
        ),
        use_case=regression_use_case,
        config=EarlyStoppingConfig(stopping_rounds=3),
        random_state=7,
    )
    pipeline.fit(X, y, split_metadata=metadata)
    assert RecordingFeatures.seen == [set(train), set(range(60))]
    assert RecordingFeatures.seen[0].isdisjoint(stop)


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
def test_stopping_uses_inner_fitted_target_transform(
    regression_use_case: UseCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    X = pd.DataFrame({"amount": np.arange(60), "cycle": np.arange(60)})
    y = np.arange(60, dtype=float)
    metadata = stopping_metadata(regression_use_case, X)
    train, stop = early_stopping.make_early_stopping_split(
        y,
        metadata,
        strategy="random",
        task="regression",
        target_classes=(),
        time_column=None,
        group_column=None,
        random_state=7,
    )
    captured: list[tuple[np.ndarray, np.ndarray]] = []
    original = LGBMRegressor.fit

    def observe(self: LGBMRegressor, X: Any, y: Any, **kwargs: Any) -> Any:
        if "eval_set" in kwargs:
            captured.append((np.asarray(y), np.asarray(kwargs["eval_set"][0][1])))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(LGBMRegressor, "fit", observe)
    pipeline = with_early_stopping(
        pipeline=build_model_pipeline(
            model=LGBMRegressor(n_estimators=10, n_jobs=1, verbosity=-1),
            feature_builder=IdentityFeatureBuilder(),
            target_transform=TargetTransformConfig(name="log1p"),
        ),
        use_case=regression_use_case,
        config=EarlyStoppingConfig(stopping_rounds=3),
        random_state=7,
    )
    pipeline.fit(X, y, split_metadata=metadata)
    assert len(captured) == 1
    np.testing.assert_allclose(captured[0][0], np.log1p(y[train]))
    np.testing.assert_allclose(captured[0][1], np.log1p(y[stop]))


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
def test_multiclass_early_stopping(
    multiclass_use_case: UseCase,
    multiclass_data_factory: Callable[..., pd.DataFrame],
) -> None:
    frame = multiclass_data_factory(120, 3)
    pipeline = with_early_stopping(
        pipeline=build_model_pipeline(
            model=LGBMClassifier(n_estimators=20, n_jobs=1, verbosity=-1),
            feature_builder=multiclass_use_case.build_feature_builder(),
        ),
        use_case=multiclass_use_case,
        config=EarlyStoppingConfig(stopping_rounds=3),
        random_state=7,
    )
    fitted = fit_estimator(
        estimator=pipeline,
        train_df=frame,
        use_case=multiclass_use_case,
    )
    assert fitted.early_stopping_info_["stopping_metric"] == "multi_logloss"
    assert fitted.predict_proba(
        frame.loc[:, list(multiclass_use_case.feature_columns)]
    ).shape == (120, 3)


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
def test_inner_selection_zero_fills_categories_missing_from_training(
    regression_use_case: UseCase,
) -> None:
    X = pd.DataFrame({"amount": np.arange(50, dtype=float), "cat": ["common"] * 50})
    y = np.arange(50, dtype=float)
    metadata = stopping_metadata(regression_use_case, X)
    _, stop = early_stopping.make_early_stopping_split(
        y=y,
        metadata=metadata,
        strategy="random",
        task="regression",
        target_classes=(),
        time_column=None,
        group_column=None,
        random_state=7,
    )
    X.loc[stop[0], "cat"] = "rare"
    pipeline = with_early_stopping(
        pipeline=build_model_pipeline(
            model=LGBMRegressor(n_estimators=10, n_jobs=1, verbosity=-1),
            feature_builder=IdentityFeatureBuilder(),
        ),
        use_case=regression_use_case,
        config=EarlyStoppingConfig(stopping_rounds=3),
        random_state=7,
    )
    selected = build_selected_pipeline(
        pipeline=pipeline,
        selection=FeatureSelection(
            selected=("amount", "cat_rare"),
            dropped=(),
            importances=pd.DataFrame(),
            fold=None,
            threshold=0.0,
        ),
    )
    selected.fit(X, y, split_metadata=metadata)
    assert selected.named_steps["preprocessor"].get_feature_names_out().tolist() == [
        "amount",
        "cat_rare",
    ]
    assert np.isfinite(selected.predict(X)).all()


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
def test_calibrated_feature_selection_retains_fold_pipelines(
    binary_use_case: UseCase,
    temporal_sample_training_df: pd.DataFrame,
) -> None:
    case = replace(
        binary_use_case, split_strategy="stratified_random", time_column=None
    )
    frame = pd.concat([temporal_sample_training_df] * 6, ignore_index=True)
    config = TrainingConfig(
        model=ModelConfig(
            model_alias="lgbm",
            model_params={"n_estimators": 12, "verbosity": -1},
            early_stopping=EarlyStoppingConfig(stopping_rounds=3),
        ),
        feature_selection=FeatureSelectionConfig(
            enabled=True, threshold=-1.0, n_repeats=1
        ),
    )
    config.calibration.n_splits = 2
    result = train_model(
        use_case=case,
        config=config,
        fit_df=frame.iloc[:40],
        validation_df=frame.iloc[40:50],
        test_df=frame.iloc[50:],
        calibration_method="sigmoid",
    )
    assert len(result.early_stopping["fits"]) == config.calibration.n_splits
    assert all(info["n_estimators_cap"] == 12 for info in result.early_stopping["fits"])
    importance = permutation_feature_importance(
        model=result.trained_pipeline,
        X=frame.iloc[50:].loc[:, list(case.feature_columns)],
        y=frame.iloc[50:]["label"],
        n_repeats=1,
    )
    assert len(importance) == config.calibration.n_splits
    features = frame.iloc[50:].loc[:, list(case.feature_columns)]
    plots = shap_beeswarm(
        model=result.trained_pipeline,
        background=features.iloc[:3],
        X=features.iloc[3:5],
        max_background=2,
        max_samples=2,
    )
    assert len(plots) == config.calibration.n_splits
    for plot in plots:
        plt.close(plot.figure)
