"""Tests for the UCI students multiclass use case."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.tree import DecisionTreeClassifier
from use_cases.students import STUDENTS_USE_CASE, StudentsInputFeatures
from use_cases.students.features import CATEGORICAL_COLUMNS, StudentsFeatureBuilder

from mlkit.data.uci import prepare_uci_snapshot
from mlkit.models.pipelines import build_model_pipeline
from mlkit.use_cases import get_use_case


def _record() -> dict[str, int | float]:
    return {
        "marital_status": 1,
        "application_mode": 1,
        "application_order": 1,
        "course": 33,
        "daytime_evening_attendance": 1,
        "previous_qualification": 1,
        "previous_qualification_grade": 120.5,
        "nacionality": 1,
        "mothers_qualification": 1,
        "fathers_qualification": 1,
        "mothers_occupation": 0,
        "fathers_occupation": 0,
        "admission_grade": 130.0,
        "displaced": 0,
        "educational_special_needs": 0,
        "debtor": 0,
        "tuition_fees_up_to_date": 1,
        "gender": 0,
        "scholarship_holder": 0,
        "age_at_enrollment": 20,
        "international": 0,
        "curricular_units_1st_sem_credited": 0,
        "curricular_units_1st_sem_enrolled": 5,
        "curricular_units_1st_sem_evaluations": 5,
        "curricular_units_1st_sem_approved": 4,
        "curricular_units_1st_sem_grade": 13.25,
        "curricular_units_1st_sem_without_evaluations": 0,
        "curricular_units_2nd_sem_credited": 0,
        "curricular_units_2nd_sem_enrolled": 5,
        "curricular_units_2nd_sem_evaluations": 5,
        "curricular_units_2nd_sem_approved": 4,
        "curricular_units_2nd_sem_grade": 14.75,
        "curricular_units_2nd_sem_without_evaluations": 0,
        "unemployment_rate": 10.1,
        "inflation_rate": -0.5,
        "gdp": -1.2,
    }


def _frame(rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    frame = pd.DataFrame([_record()] * rows)
    frame["age_at_enrollment"] = rng.integers(17, 40, rows)
    frame["course"] = rng.choice([33, 171, 8014], rows)
    frame["application_mode"] = rng.choice([1, 2, 5], rows)
    frame["marital_status"] = rng.choice([1, 2, 3], rows)
    frame["gender"] = rng.integers(0, 2, rows)
    frame["admission_grade"] = rng.uniform(95, 190, rows)
    frame["curricular_units_1st_sem_grade"] = rng.uniform(0, 20, rows)
    frame["curricular_units_2nd_sem_grade"] = rng.uniform(0, 20, rows)
    frame["inflation_rate"] = rng.uniform(-1, 3, rows)
    frame["target"] = np.arange(rows) % 3
    return frame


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
@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("course", 42),
        ("gender", 2),
        ("age_at_enrollment", -1),
        ("curricular_units_1st_sem_grade", 20.1),
        ("admission_grade", float("inf")),
        ("inflation_rate", float("nan")),
        ("nacionality", None),
    ],
)
def test_schema_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        StudentsInputFeatures.model_validate(_record() | {field: value})


@pytest.mark.usecase
@pytest.mark.unit
def test_builder_marks_categories_without_mutating_input() -> None:
    source = _frame(6).drop(columns="target")
    original = source.copy()
    result = StudentsFeatureBuilder().fit_transform(source)
    pd.testing.assert_frame_equal(source, original)
    assert all(
        isinstance(result[name].dtype, pd.CategoricalDtype)
        for name in CATEGORICAL_COLUMNS
    )
    assert pd.api.types.is_numeric_dtype(result["curricular_units_1st_sem_grade"])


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
