"""Tests for garment productivity regression."""

import shlex
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _case_support import (
    productivity_record as _record,
)
from pydantic import ValidationError
from use_cases.productivity import (
    PRODUCTIVITY_USE_CASE,
    ProductivityInputFeatures,
)

pytestmark = pytest.mark.usecase


@pytest.mark.unit
def test_productivity_schema_retains_fractional_and_missing_values() -> None:
    record = ProductivityInputFeatures.model_validate(_record())
    assert record.no_of_workers == 45.5
    assert record.idle_time == 0.5
    assert record.wip is None
    for field, value in (("team", 1.5), ("wip", -1), ("smv", float("inf"))):
        with pytest.raises(ValidationError):
            ProductivityInputFeatures.model_validate(_record() | {field: value})
    frame = pd.DataFrame([_record() | {"actual_productivity": 1.12}])
    assert PRODUCTIVITY_USE_CASE.validate(frame).loc[0, "actual_productivity"] == 1.12


@pytest.mark.unit
def test_productivity_pipeline_uses_temporal_sample_monitoring() -> None:
    directory = Path(__file__).resolve().parents[4] / "pipeline" / "productivity"
    params = yaml.safe_load((directory / "params.yaml").read_text())
    main = yaml.safe_load((directory / "dvc.yaml").read_text())
    monitoring = yaml.safe_load((directory / "monitoring/dvc.yaml").read_text())
    fetch = shlex.split(main["stages"]["fetch_and_prepare_uci"]["cmd"])
    split = shlex.split(main["stages"]["create_split"]["cmd"])
    serve = shlex.split(monitoring["stages"]["serve_samples"]["cmd"])
    assert params["dataset_id"] == 597
    assert params["target_transform"]["name"] == "log1p"
    assert fetch[fetch.index("--date-column") + 1 :][:2] == ["date", "%m/%d/%Y"]
    assert split[split.index("--dataset_name") + 1] == "prepared.parquet"
    assert serve[serve.index("--drop_columns") + 1] == "actual_productivity"
