"""Students' dropout and academic success multiclass use case."""

from mlkit.use_cases.base import ClassTargetValues, UseCase

from .features import CATEGORICAL_COLUMNS, StudentsFeatureBuilder
from .schema import StudentsInputFeatures

STUDENTS_USE_CASE = UseCase(
    name="students",
    description="Three category classification task to predict whether at the end of the normal duration of the course a student will have droped out (class 0), be still enrolled (class 1) or have graduated (class 2).",
    task="classification",
    target_column="target",
    feature_schema=StudentsInputFeatures,
    feature_builder_factory=StudentsFeatureBuilder,
    categorical_columns=CATEGORICAL_COLUMNS,
    split_strategy="stratified_random",
    time_column=None,
    target_values=ClassTargetValues((0, 1, 2)),
)

__all__ = ["STUDENTS_USE_CASE", "StudentsFeatureBuilder", "StudentsInputFeatures"]
