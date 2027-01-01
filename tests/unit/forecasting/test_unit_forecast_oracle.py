"""Tests for observed-future forecasting covariate generation."""

from pathlib import Path

import pandas as pd
import pytest

from mlkit.config import RuntimeSettings
from mlkit.data.storage import write_parquet_dataset
from mlkit.forecasting import oracle
from mlkit.use_cases import ForecastingUseCase


@pytest.mark.parametrize(
    "cutoff", ["NaT", "2020-01-01 00:21", "2020-01-01 00:20+00:00"]
)
def test_oracle_rejects_invalid_cutoff(
    tmp_path: Path, oracle_case: ForecastingUseCase, cutoff: str
) -> None:
    with pytest.raises(ValueError, match="cutoff"):
        oracle.prepare_oracle_future(
            "prepared", tmp_path / "future.parquet", cutoff, use_case=oracle_case
        )


def test_oracle_requires_dynamic_features(
    tmp_path: Path, forecast_case: ForecastingUseCase
) -> None:
    with pytest.raises(ValueError, match="without dynamic features"):
        oracle.prepare_oracle_future(
            "prepared",
            tmp_path / "future.parquet",
            "2020-01-01",
            use_case=forecast_case,
        )


def test_oracle_writes_observed_future_covariates(
    tmp_path: Path,
    oracle_case: ForecastingUseCase,
    oracle_history: pd.DataFrame,
) -> None:
    settings = RuntimeSettings(project_root=tmp_path)
    write_parquet_dataset(
        df=oracle_history,
        dataset_name="prepared",
        timestamp_column="time",
        settings=settings,
    )
    output = tmp_path / "future.parquet"

    oracle.prepare_oracle_future(
        dataset_name="prepared",
        output_path=output,
        cutoff="2020-01-01 00:20",
        use_case=oracle_case,
        settings=settings,
    )

    future = pd.read_parquet(output)
    assert future["zone"].tolist() == (["a"] * 6 + ["b"] * 6 + ["c"] * 6)
    assert future["time"].min() == pd.Timestamp("2020-01-01 00:30")
    assert future["time"].max() == pd.Timestamp("2020-01-01 01:20")
