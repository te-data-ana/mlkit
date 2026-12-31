from collections.abc import Callable

import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error

from mlkit.config.schemas import (
    FeatureSelectionConfig,
    ModelConfig,
    TargetTransformConfig,
    TrainingConfig,
)
from mlkit.training import train_model
from mlkit.use_cases import UseCase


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
