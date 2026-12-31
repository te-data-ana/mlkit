"""Tests for the UCI bicycle rental regression use case."""

import shlex
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _case_support import (
    bikerent_record as _record,
)
from pydantic import ValidationError
from use_cases.bikerent import (
    BIKERENT_USE_CASE,
    BikerentInputFeatures,
)

from mlkit.config import load_config

pytestmark = pytest.mark.usecase


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("season", 5),
        ("mnth", 0),
        ("mnth", 1.5),
        ("hr", 24),
        ("holiday", 2),
        ("weekday", -1),
        ("workingday", -1),
        ("weathersit", 0),
        ("temp", -0.01),
        ("atemp", 1.01),
        ("hum", float("nan")),
        ("windspeed", float("inf")),
    ],
)
def test_invalid_features(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        BikerentInputFeatures.model_validate(_record() | {field: value})


@pytest.mark.unit
def test_schema_and_target_boundaries() -> None:
    BikerentInputFeatures.model_validate(_record() | {"hr": 0, "temp": 1.0})
    missing = _record()
    del missing["hr"]
    with pytest.raises(ValidationError):
        BikerentInputFeatures.model_validate(missing)
    validated = BIKERENT_USE_CASE.validate(pd.DataFrame([_record() | {"cnt": 0}]))
    assert validated.loc[0, "cnt"] == 0
    for target in (-1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            BIKERENT_USE_CASE.validate(pd.DataFrame([_record() | {"cnt": target}]))


@pytest.mark.unit
def test_bikerent_configuration_and_pipeline_wiring() -> None:
    root = Path(__file__).resolve().parents[4]
    pipeline_dir = root / "pipeline" / "bikerent"
    config, _ = load_config(file=pipeline_dir / "params.yaml")
    assert config.use_case == "bikerent"
    assert config.target_transform.name == "log1p"
    main = yaml.safe_load((pipeline_dir / "dvc.yaml").read_text())["stages"]
    monitoring = yaml.safe_load((pipeline_dir / "monitoring" / "dvc.yaml").read_text())[
        "stages"
    ]
    fetch = shlex.split(main["fetch_and_prepare_uci"]["cmd"])
    assert fetch[fetch.index("--dataset-id") + 1] == "${dataset_id}"
    assert (
        yaml.safe_load((pipeline_dir / "params.yaml").read_text())["dataset_id"] == 275
    )
    split = shlex.split(main["create_split"]["cmd"])
    assert split[split.index("--dataset_name") + 1] == "prepared.parquet"
    serve = shlex.split(monitoring["serve_samples"]["cmd"])
    assert serve[serve.index("--sample_size") + 1] == "1000"
    assert serve[serve.index("--drop_columns") + 1] == "cnt"
    assert "--timestamp" not in serve
    assert "monitoring.parquet" in serve[serve.index("--input_parquet") + 1]
    assert set(monitoring) == {
        "serve_samples",
        "ingest_prediction_logs",
        "ingest_error_logs",
        "monitor",
    }
