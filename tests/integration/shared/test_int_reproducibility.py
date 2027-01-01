"""Reproduce seeded single-worker training in independent Python processes."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mlkit.config.forecasting import ForecastFeatures
from mlkit.config.schemas import ModelConfig, TrainingConfig, TrainingSeedOverrides
from mlkit.config.tuning import TuningConfig
from mlkit.forecasting.training import predict_forecast, train_forecast
from mlkit.training.model_training import train_model
from mlkit.training.tuning import optimize_hyperparameters
from mlkit.use_cases import ContinuousTargetValues, ForecastingUseCase, UseCase
from tests.support.data import regression_frame
from tests.support.forecasting import forecast_history
from tests.support.schemas import RegressionFeatures


def _tabular_result() -> dict[str, Any]:
    case = UseCase(
        name="reproducible_regression",
        description=None,
        task="regression",
        target_column="target",
        feature_schema=RegressionFeatures,
        split_strategy="random",
        target_values=ContinuousTargetValues(),
    )
    config = TrainingConfig(
        model=ModelConfig("dt", {}),
        random_state=19,
        seed_overrides=TrainingSeedOverrides(training=23, model=29),
        tuning=TuningConfig(enabled=True, n_trials=3, n_splits=2, metric="mae"),
    )
    rows = regression_frame(48)
    tuning = optimize_hyperparameters(
        use_case=case,
        config=config,
        train_df=rows.iloc[:32],
        n_jobs=1,
    )
    trained = train_model(
        use_case=case,
        config=config,
        fit_df=rows.iloc[:32],
        validation_df=rows.iloc[32:40],
        test_df=rows.iloc[40:],
        model_params_override=tuning.best_params,
        n_jobs=1,
    )
    assert all(
        trained.model_config[name] == value
        for name, value in tuning.best_params.items()
    )
    predictions = trained.trained_pipeline.predict(
        rows.iloc[40:][list(case.feature_columns)]
    )
    return {
        "seeds": [config.training_seed, config.model_seed],
        "model_seed": trained.trained_pipeline.named_steps["model"].random_state,
        "params": tuning.best_params,
        "score": tuning.best_score,
        "predictions": predictions.tolist(),
    }


def _forecast_result() -> dict[str, Any]:
    case = ForecastingUseCase(
        name="reproducible_forecast",
        description=None,
        series_column="zone",
        time_column="time",
        target_column="target",
        frequency="10min",
        horizon=3,
    )
    history = forecast_history(periods=40, series=("a", "b"))
    result = train_forecast(
        use_case=case,
        df=history,
        model_alias="ridge",
        min_history=4,
        season_length=3,
        features=ForecastFeatures(lags=[1, 3]),
        random_state=19,
        training_random_state=23,
        model_random_state=29,
        n_jobs=1,
        num_validation_windows=2,
        tuning=TuningConfig(enabled=True, n_trials=3, n_splits=2, metric="mae"),
    )
    assert result.tuning is not None
    assert all(
        result.model_config[name] == value
        for name, value in result.tuning.best_params.items()
    )
    predictions = predict_forecast(
        model=result.model,
        use_case=case,
        history_df=history,
        features=result.features,
        min_history=result.min_history,
        series_ids=result.series_ids,
        fitted_cutoff=result.cutoff,
    )
    return {
        "seeds": [result.training_seed, result.model_seed],
        "tuning_seeds": [result.tuning.random_state, result.tuning.model_random_state],
        "params": result.tuning.best_params,
        "score": result.tuning.best_score,
        "index": [[row.zone, row.time.isoformat()] for row in predictions.itertuples()],
        "predictions": predictions["prediction"].tolist(),
    }


@pytest.mark.parametrize("workflow", ["tabular", "forecast"])
def test_single_worker_workflow_reproduces_in_fresh_processes(
    workflow: str, tmp_path: Path
) -> None:
    results = []
    for run in range(2):
        output = tmp_path / f"{workflow}-{run}.json"
        script = (
            "import json, sys; "
            "from tests.integration.shared import test_int_reproducibility as checks; "
            f"result = checks._{workflow}_result(); "
            "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(result))"
        )
        env = os.environ | {
            "PYTHONHASHSEED": str(run),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        completed = subprocess.run(
            [sys.executable, "-c", script, str(output)],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        results.append(json.loads(output.read_text(encoding="utf-8")))

    first, second = results
    assert first["seeds"] == second["seeds"] == [23, 29]
    if workflow == "tabular":
        assert first["model_seed"] == second["model_seed"] == 29
    else:
        assert first["tuning_seeds"] == second["tuning_seeds"] == [23, 29]
        assert first["index"] == second["index"] and len(first["index"]) == 6
    assert first["params"] == second["params"]
    assert first["params"]
    assert first["score"] == pytest.approx(second["score"], rel=1e-10, abs=1e-10)
    assert len(first["predictions"]) == len(second["predictions"]) > 0
    np.testing.assert_allclose(
        first["predictions"], second["predictions"], rtol=1e-10, atol=1e-10
    )
