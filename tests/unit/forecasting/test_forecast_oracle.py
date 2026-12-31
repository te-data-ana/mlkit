"""Tests for observed-future forecasting covariate generation."""

from pathlib import Path

import pytest

from mlkit.forecasting import oracle as forecast_oracle
from mlkit.use_cases import ForecastingUseCase
from tests.support.integration_cases import (
    forecast_oracle_oracle_case as oracle_case,
)
from tests.support.integration_cases import (
    forecast_oracle_oracle_history as oracle_history,
)

__all__ = ["oracle_case", "oracle_history"]

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "cutoff", ["NaT", "2020-01-01 00:21", "2020-01-01 00:20+00:00"]
)
def test_oracle_rejects_invalid_cutoff(
    tmp_path: Path, oracle_case: ForecastingUseCase, cutoff: str
) -> None:
    with pytest.raises(ValueError, match="cutoff"):
        forecast_oracle.prepare_oracle_future(
            "prepared", tmp_path / "future.parquet", cutoff, use_case=oracle_case
        )


def test_oracle_requires_dynamic_features(
    tmp_path: Path, forecast_case: ForecastingUseCase
) -> None:
    with pytest.raises(ValueError, match="without dynamic features"):
        forecast_oracle.prepare_oracle_future(
            "prepared",
            tmp_path / "future.parquet",
            "2020-01-01",
            use_case=forecast_case,
        )
