"""Tests for the UCI students multiclass use case."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _case_support import (
    students_frame as _frame,
)
from sklearn.tree import DecisionTreeClassifier
from use_cases.students import STUDENTS_USE_CASE
from use_cases.students.features import StudentsFeatureBuilder

from mlkit.data.uci import prepare_uci_snapshot
from mlkit.models.pipelines import build_model_pipeline
from mlkit.use_cases import get_use_case


@pytest.mark.usecase
@pytest.mark.integration
def test_contract_and_snapshot_mapping(tmp_path: Path) -> None:
    assert get_use_case("students") is STUDENTS_USE_CASE
    assert len(STUDENTS_USE_CASE.feature_columns) == 36
    source = _frame(6).drop(columns="target")
    source.to_parquet(tmp_path / "features.parquet")
    pd.DataFrame({"Target": ["Dropout", "Enrolled", "Graduate"] * 2}).to_parquet(
        tmp_path / "targets.parquet"
    )
    prepare_uci_snapshot(
        snapshot_dir=tmp_path,
        output_path=tmp_path / "prepared.parquet",
        use_case=STUDENTS_USE_CASE,
        target_mappings={"target": {"Dropout": 0, "Enrolled": 1, "Graduate": 2}},
    )
    prepared = pd.read_parquet(tmp_path / "prepared.parquet")
    assert prepared["target"].tolist() == [0, 1, 2, 0, 1, 2]
    assert prepared["curricular_units_2nd_sem_grade"].iloc[0] != int(
        prepared["curricular_units_2nd_sem_grade"].iloc[0]
    )


@pytest.mark.usecase
@pytest.mark.integration
def test_student_categories_are_usable_in_model_pipeline() -> None:
    frame = STUDENTS_USE_CASE.validate(_frame(30))
    pipeline = build_model_pipeline(
        model=DecisionTreeClassifier(random_state=42),
        feature_builder=StudentsFeatureBuilder(),
    )
    pipeline.fit(frame.drop(columns="target"), frame["target"])
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    assert any(name.startswith("course_") for name in names)
    assert "curricular_units_1st_sem_grade" in names
    assert np.isfinite(pipeline.predict_proba(frame.drop(columns="target"))).all()
