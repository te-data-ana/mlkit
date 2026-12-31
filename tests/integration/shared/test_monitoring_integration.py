from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from mlkit.monitoring import core
from mlkit.use_cases import UseCase


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:The resulting number of chunks is too low.",
)
def test_regression_monitoring_unlabeled_analysis(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    frame = regression_data_factory(150)
    frame["predicted_value"] = frame["target"] + 1
    frame["model_version"] = 1
    report = core.build_monitoring_report(
        reference=frame.iloc[:100],
        analysis=frame.iloc[100:].drop(columns="target"),
        use_case=regression_use_case,
        source_analysis="batch",
    ).summary
    analysis = report.loc[report["period"] == "analysis"].iloc[0]
    reference = report.loc[report["period"] == "reference"]
    assert analysis["prediction_count"] == 50
    assert np.isfinite(analysis["dle_mae"])
    assert np.isfinite(analysis["dle_rmse"])
    assert pd.isna(analysis["realized_mae"])
    assert (reference["realized_mae"] == 1.0).all()


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'future.no_silent_downcasting' is deprecated",
    "ignore:The resulting number of chunks is too low.",
)
def test_regression_monitoring_with_categorical_strings(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    class Features(BaseModel):
        amount: float
        cycle: float
        color: str

    use_case = replace(
        regression_use_case, feature_schema=Features, categorical_columns=("color",)
    )
    frame = regression_data_factory(150)
    frame["color"] = ["red", "white"] * 75
    frame["predicted_value"] = frame["target"] + 1
    frame["model_version"] = 1
    original_infer_string = pd.get_option("future.infer_string")
    report = core.build_monitoring_report(
        reference=frame.iloc[:100],
        analysis=frame.iloc[100:].drop(columns="target"),
        use_case=use_case,
        source_analysis="batch",
    ).summary
    analysis = report.loc[report["period"] == "analysis"].iloc[0]
    assert analysis["prediction_count"] == 50
    assert np.isfinite(analysis["dle_mae"])
    assert np.isfinite(analysis["dle_rmse"])
    assert pd.get_option("future.infer_string") == original_infer_string


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'future.no_silent_downcasting' is deprecated",
    "ignore:The resulting number of chunks is too low.",
)
def test_undated_reference_has_six_baselines_and_monthly_drift(
    binary_use_case: UseCase,
    valid_reference_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    use_case = replace(
        binary_use_case, time_column=None, split_strategy="stratified_random"
    )
    reference = pd.concat([valid_reference_df] * 100, ignore_index=True).drop(
        columns="reference_date"
    )
    analysis = reference.iloc[:180].drop(columns="label").copy()
    analysis["timestamp"] = pd.to_datetime(["2026-02-01"] * 90 + ["2026-03-01"] * 90)
    analysis["latency_ms"] = 10.0
    errors = analysis.iloc[:40].copy()
    errors["timestamp"] = pd.Timestamp("2026-04-01")
    report = core.build_monitoring_report(
        reference,
        analysis,
        use_case=use_case,
        errors=errors,
        model_version=1,
        output_dir=tmp_path,
    )

    baseline = report.summary.loc[report.summary["period"] == "reference"]
    monthly = report.summary.loc[report.summary["period"] == "analysis"]
    assert len(baseline) == 6
    assert baseline["timestamp"].isna().all()
    assert baseline["prediction_count"].tolist() == [50] * 6
    for metric in (
        "cbpe_roc_auc",
        "univariate_drift_alert_count",
        "reconstruction_drift_alert_count",
    ):
        assert baseline[metric].notna().all()
    assert monthly["timestamp"].tolist() == list(
        pd.to_datetime(["2026-02-01", "2026-03-01", "2026-04-01"])
    )
    assert monthly["prediction_count"].iloc[:2].tolist() == [90, 90]
    assert pd.isna(monthly["prediction_count"].iloc[2])
    assert monthly["api_request_count"].tolist() == [90, 90, 40]
    assert monthly["api_error_rate"].iloc[2] == 1
    assert monthly["cbpe_roc_auc"].iloc[:2].notna().all()
    assert pd.isna(monthly["cbpe_roc_auc"].iloc[2])
    assert monthly["univariate_drift_alert_count"].notna().all()
    assert monthly["reconstruction_drift_alert_count"].notna().all()
    assert report.summary_path is not None
    persisted = pd.read_csv(report.summary_path)
    assert persisted["chunk"].tolist() == report.summary["chunk"].tolist()
    assert (
        persisted.loc[persisted["period"] == "reference", "cbpe_roc_auc"].notna().all()
    )
