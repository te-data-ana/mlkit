"""Tests for the Secondary Mushroom use case."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _case_support import (
    mushroom_record as _record,
)
from pydantic import ValidationError
from sklearn.linear_model import LogisticRegression
from use_cases.mushroom import (
    MUSHROOM_USE_CASE,
    MushroomFeatureBuilder,
    MushroomInputFeatures,
)
from use_cases.mushroom.features import MISSING_CATEGORY, NULLABLE_CATEGORIES

from mlkit.data.uci import prepare_uci_snapshot
from mlkit.models.pipelines import build_model_pipeline
from mlkit.use_cases import get_use_case


def _features(rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    frame = pd.DataFrame([_record()] * rows)
    for column, choices in {
        "cap_shape": ["b", "x", "f"],
        "cap_surface": [None, "s", "d"],
        "cap_color": ["n", "w", "y"],
        "does_bruise_or_bleed": ["f", "t"],
        "gill_attachment": [None, "a", "x"],
        "gill_spacing": [None, "c", "d"],
        "gill_color": ["w", "n", "f"],
        "stem_root": [None, "b", "f"],
        "stem_surface": [None, "s", "f"],
        "stem_color": ["w", "n", "f"],
        "veil_type": [None, "u"],
        "veil_color": [None, "w", "n"],
        "has_ring": ["f", "t"],
        "ring_type": [None, "f", "e"],
        "spore_print_color": [None, "w", "n"],
        "habitat": ["d", "g", "l"],
        "season": ["a", "s", "u", "w"],
    }.items():
        frame[column] = rng.choice(choices, size=rows)
    for column in ("cap_diameter", "stem_height", "stem_width"):
        frame[column] = rng.uniform(0, 20, size=rows)
    return frame


@pytest.mark.usecase
@pytest.mark.integration
def test_contract_discovery_and_schema() -> None:
    assert get_use_case("mushroom") is MUSHROOM_USE_CASE
    assert MUSHROOM_USE_CASE.target_column == "class"
    assert MUSHROOM_USE_CASE.time_column is None
    assert MUSHROOM_USE_CASE.split_strategy == "stratified_random"
    assert len(MUSHROOM_USE_CASE.feature_columns) == 20
    record = _record()
    assert MushroomInputFeatures(**record).cap_surface is None
    assert MushroomInputFeatures(**(record | {"cap_surface": "d", "stem_root": "f"}))
    assert MushroomInputFeatures(
        **(record | {"gill_attachment": "?", "ring_type": "?"})
    )
    del record["cap_surface"]
    with pytest.raises(ValidationError):
        MushroomInputFeatures(**record)


@pytest.mark.usecase
@pytest.mark.integration
def test_snapshot_mapping_and_validation(tmp_path: Path) -> None:
    source = _features(4)
    source.columns = source.columns.str.replace("_", "-")
    source.to_parquet(tmp_path / "features.parquet")
    pd.DataFrame({"class": ["p", "e", "p", "e"]}).to_parquet(
        tmp_path / "targets.parquet"
    )
    output = tmp_path / "prepared.parquet"
    mappings = {"class": {"p": 0, "e": 1}}
    prepare_uci_snapshot(
        tmp_path, output, target_mappings=mappings, use_case=MUSHROOM_USE_CASE
    )
    prepared = pd.read_parquet(output)
    assert list(prepared.columns) == [*MUSHROOM_USE_CASE.feature_columns, "class"]
    assert prepared["class"].tolist() == [0, 1, 0, 1]


@pytest.mark.usecase
@pytest.mark.integration
def test_features_and_preprocessor_handle_missing_categories() -> None:
    source = MUSHROOM_USE_CASE.validate(_features(40))
    source["veil_type"] = None
    original = source.copy(deep=True)
    transformed = MushroomFeatureBuilder().fit_transform(source)
    pd.testing.assert_frame_equal(source, original)
    assert (transformed["veil_type"] == MISSING_CATEGORY).all()
    assert all(not transformed[column].isna().any() for column in NULLABLE_CATEGORIES)

    pipeline = build_model_pipeline(
        model=LogisticRegression(),
        feature_builder=MushroomFeatureBuilder(),
    )
    pipeline.fit(source, np.arange(len(source)) % 2)
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    assert "veil_type_na" in names
    assert "cap_diameter" in names
    unseen = pd.DataFrame([_record() | {"veil_type": "p", "cap_shape": "s"}])
    assert np.isfinite(pipeline.predict_proba(unseen)).all()
