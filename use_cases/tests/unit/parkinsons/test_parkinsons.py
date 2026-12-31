"""Tests for Parkinson's telemonitoring."""

import shlex
from pathlib import Path

import pytest
import yaml
from _case_support import (
    parkinsons_record as _record,
)
from pydantic import ValidationError
from use_cases.parkinsons import ParkinsonsInputFeatures

pytestmark = pytest.mark.usecase


@pytest.mark.unit
def test_parkinsons_schema_validates_demographics_and_finite_values() -> None:
    ParkinsonsInputFeatures.model_validate(_record())
    for field, value in (("sex", 2), ("age", -1), ("jitter_pct", float("nan"))):
        with pytest.raises(ValidationError):
            ParkinsonsInputFeatures.model_validate(_record() | {field: value})


@pytest.mark.unit
def test_parkinsons_pipeline_excludes_ids_from_api_samples() -> None:
    directory = Path(__file__).resolve().parents[4] / "pipeline" / "parkinsons"
    params = yaml.safe_load((directory / "params.yaml").read_text())
    main = yaml.safe_load((directory / "dvc.yaml").read_text())
    monitoring = yaml.safe_load((directory / "monitoring/dvc.yaml").read_text())
    fetch = shlex.split(main["stages"]["fetch_and_prepare_uci"]["cmd"])
    serve = shlex.split(monitoring["stages"]["serve_samples"]["cmd"])
    assert params["dataset_id"] == 189
    assert fetch[fetch.index("--select-target") + 1] == "total_updrs"
    assert serve[serve.index("--drop_columns") + 1 :] == [
        "total_updrs",
        "subject_id",
    ]
