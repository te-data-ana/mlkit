"""Tests for observed-future forecasting covariate generation."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from mlkit.config.settings import RuntimeSettings
from mlkit.data.storage import write_parquet_dataset
from mlkit.forecasting import oracle as forecast_oracle
from mlkit.use_cases import ForecastingUseCase
from tests.support.integration_cases import (
    forecast_oracle_oracle_case as oracle_case,
)
from tests.support.integration_cases import (
    forecast_oracle_oracle_history as oracle_history,
)

__all__ = ["oracle_case", "oracle_history"]

pytestmark = pytest.mark.integration


def test_oracle_writes_complete_feature_only_horizon(
    tmp_path: Path, oracle_case: ForecastingUseCase, oracle_history: pd.DataFrame
) -> None:
    settings = RuntimeSettings(project_root=tmp_path)
    write_parquet_dataset(
        oracle_history, "prepared", timestamp_column="time", settings=settings
    )
    output = tmp_path / "output" / "future.parquet"
    forecast_oracle.prepare_oracle_future(
        dataset_name="prepared",
        output_path=output,
        cutoff="2020-01-01 00:20",
        use_case=oracle_case,
        settings=settings,
    )
    actual = pd.read_parquet(output)
    expected = oracle_history.loc[
        oracle_history["time"] > pd.Timestamp("2020-01-01 00:20"),
        ["zone", "time", "temperature", "wind_speed"],
    ].reset_index(drop=True)
    expected["temperature"] = expected["temperature"].astype(float)
    pd.testing.assert_frame_equal(actual, expected)
    assert len(actual) == 3 * oracle_case.horizon


def test_generic_cli_resolves_use_case_and_writes_future(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    oracle_case: ForecastingUseCase,
    oracle_history: pd.DataFrame,
) -> None:
    settings = RuntimeSettings(project_root=tmp_path)
    write_parquet_dataset(
        oracle_history, "prepared", timestamp_column="time", settings=settings
    )
    monkeypatch.setenv("MLKIT_PROJECT_ROOT", str(tmp_path))

    def get_case(name: str) -> ForecastingUseCase:
        assert name == oracle_case.name
        return oracle_case

    monkeypatch.setattr(forecast_oracle, "get_forecasting_use_case", get_case)
    output = tmp_path / "future.parquet"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "forecast_oracle",
            "--use-case",
            oracle_case.name,
            "--dataset-name",
            "prepared",
            "--future",
            str(output),
            "--cutoff",
            "2020-01-01 00:20",
        ],
    )
    forecast_oracle.main()
    assert len(pd.read_parquet(output)) == 3 * oracle_case.horizon


def test_oracle_module_runs_as_a_command() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "mlkit.forecasting.oracle", "--help"],
        capture_output=True,
        check=True,
        text=True,
    )
    assert "--future" in result.stdout
    assert "--cutoff" in result.stdout
    assert not result.stderr


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("missing_row", "exactly the forecast horizon"),
        ("duplicate_row", "exactly the forecast horizon"),
        ("missing_value", "contain no nulls"),
        ("infinite_value", "finite numeric"),
        ("missing_cutoff", "cutoff must occur"),
    ],
)
def test_oracle_rejects_invalid_future(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    oracle_case: ForecastingUseCase,
    oracle_history: pd.DataFrame,
    change: str,
    message: str,
) -> None:
    row = (oracle_history["zone"] == "b") & (
        oracle_history["time"] == pd.Timestamp("2020-01-01 00:30")
    )
    if change == "missing_row":
        oracle_history = oracle_history.loc[~row]
    elif change == "duplicate_row":
        oracle_history = pd.concat([oracle_history, oracle_history.loc[row]])
    elif change == "missing_value":
        oracle_history.loc[row, "wind_speed"] = None
    elif change == "infinite_value":
        oracle_history.loc[row, "wind_speed"] = float("inf")
    else:
        oracle_history = oracle_history.loc[
            ~(
                (oracle_history["zone"] == "b")
                & (oracle_history["time"] == pd.Timestamp("2020-01-01 00:20"))
            )
        ]
    monkeypatch.setattr(
        forecast_oracle, "read_forecast_history", lambda **_: oracle_history
    )
    with pytest.raises(ValueError, match=message):
        forecast_oracle.prepare_oracle_future(
            "prepared",
            tmp_path / "future.parquet",
            "2020-01-01 00:20",
            use_case=oracle_case,
        )
    assert not (tmp_path / "future.parquet").exists()
