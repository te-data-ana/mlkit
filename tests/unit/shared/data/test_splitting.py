import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from mlkit.data import splitting
from mlkit.use_cases import UseCase
from tests.support.integration_cases import (
    splitting_data_dir as data_dir,
)
from tests.support.integration_cases import (
    splitting_parts as _parts,
)

__all__ = ["data_dir"]


@pytest.mark.unit
def test_multiclass_split_requires_all_classes(
    multiclass_use_case: UseCase,
    multiclass_data_factory: Callable[[int], pd.DataFrame],
    data_dir: Path,
) -> None:
    frame = multiclass_data_factory(90)
    with pytest.raises(ValueError, match="all classes"):
        splitting.create_data_splits(
            use_case=multiclass_use_case,
            df=frame[frame["label"] != 2],
        )


@pytest.mark.unit
def test_group_split_rejects_missing_or_insufficient_groups(
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
    data_dir: Path,
) -> None:
    use_case = replace(
        regression_use_case,
        split_strategy="group_random",
        group_column="subject_id",
        metadata_fields={"subject_id": int},
    )
    frame = regression_data_factory(20)
    with pytest.raises(ValueError, match="group identifiers"):
        splitting.create_data_splits(use_case, frame)
    frame["subject_id"] = 1
    with pytest.raises(ValueError, match="too small"):
        splitting.create_data_splits(use_case, frame)


@pytest.mark.unit
def test_group_split_rejects_stratification() -> None:
    frame = pd.DataFrame({"subject_id": [1, 2], "target": [0, 1]})
    with pytest.raises(ValueError, match="does not support stratification"):
        splitting._random_parts(
            df=frame,
            target="target",
            fractions=splitting._fractions(0.1, 0.1, 0.1),
            random_state=42,
            stratified=True,
            group_column="subject_id",
        )


@pytest.mark.unit
def test_random_largest_remainders_and_zero_monitoring(
    random_use_case: UseCase, data_dir: Path
) -> None:
    df = pd.DataFrame({"id": range(101), "label": [0, 1] * 50 + [0]})
    metadata = splitting.create_data_splits(
        random_use_case, df, split_name="s", monitoring_fraction=0
    )
    assert [len(part) for part in _parts(data_dir)] == [81, 10, 10, 0]
    assert metadata.monitoring_rows == metadata.monitoring_actual_fraction == 0
    assert list(_parts(data_dir)[3].columns) == list(df.columns)


@pytest.mark.unit
@pytest.mark.parametrize(
    "values",
    [
        {"validation_fraction": -0.1},
        {"test_fraction": 0},
        {"monitoring_fraction": -0.1},
        {"test_fraction": True},
        {"test_fraction": float("nan")},
        {"monitoring_fraction": float("inf")},
        {"validation_fraction": 0.5, "test_fraction": 0.4, "monitoring_fraction": 0.1},
    ],
)
def test_invalid_fractions_do_not_write(
    random_use_case: UseCase, data_dir: Path, values: dict[str, float]
) -> None:
    df = pd.DataFrame({"label": [0, 1] * 50})
    with pytest.raises(ValueError, match="fraction"):
        splitting.create_data_splits(random_use_case, df, **values)
    assert not (data_dir / "splits").exists()


@pytest.mark.unit
def test_invalid_temporal_groups_and_classes_do_not_write(
    binary_use_case: UseCase, data_dir: Path
) -> None:
    df = pd.DataFrame({"reference_date": ["2026-01-01"] * 8, "label": [0, 1] * 4})
    with pytest.raises(ValueError, match="timestamp groups"):
        splitting.create_data_splits(binary_use_case, df)
    df["reference_date"] = pd.date_range("2026-01-01", periods=8)
    df["label"] = [0] * 4 + [1] * 4
    with pytest.raises(ValueError, match="all target classes"):
        splitting.create_data_splits(binary_use_case, df)
    df.loc[0, "reference_date"] = pd.NaT
    with pytest.raises(ValueError, match="timestamps"):
        splitting.create_data_splits(binary_use_case, df)
    assert not (data_dir / "splits").exists()


@pytest.mark.unit
def test_metadata_rejects_invalid_json_and_inconsistent_counts(
    random_use_case: UseCase, data_dir: Path
) -> None:
    path = data_dir / "bad.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.json"):
        splitting.load_split_metadata(path)
    metadata = splitting.create_data_splits(
        random_use_case, pd.DataFrame({"label": [0, 1] * 50}), split_name="s"
    )
    payload = metadata.model_dump(exclude_none=True)
    payload["fit_rows"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Actual fraction"):
        splitting.load_split_metadata(path)


@pytest.mark.unit
def test_temporal_metadata_rejects_overlapping_bounds(
    binary_use_case: UseCase, data_dir: Path
) -> None:
    df = pd.DataFrame(
        {
            "reference_date": pd.date_range("2026-01-01", periods=100),
            "label": [0, 1] * 50,
        }
    )
    metadata = splitting.create_data_splits(binary_use_case, df, split_name="s")
    payload = metadata.model_dump(exclude_none=True)
    payload["validation_start"] = payload["fit_end"]
    path = data_dir / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="ordered and disjoint"):
        splitting.load_split_metadata(path)
