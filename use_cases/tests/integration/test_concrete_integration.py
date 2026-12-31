"""Tests for the concrete regression contract."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from _case_support import (
    concrete_record as _record,
)
from use_cases.concrete import CONCRETE_USE_CASE

from mlkit.data.uci import fetch_uci_snapshot, prepare_uci_snapshot
from mlkit.use_cases import get_use_case


@pytest.mark.usecase
@pytest.mark.integration
def test_uci_snapshot_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = pd.DataFrame([_record(), _record(), _record() | {"age": 14}])
    features.columns = [
        "Cement",
        "Blast Furnace Slag",
        "Fly Ash",
        "Water",
        "Superplasticizer",
        "Coarse Aggregate",
        "Fine Aggregate",
        "Age",
    ]
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=features,
            targets=pd.DataFrame(
                {"Concrete compressive strength": [33.25, 33.25, 12.5]}
            ),
            ids=None,
        ),
        variables=pd.DataFrame({"name": list(features.columns)}),
        metadata={},
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    assert get_use_case("concrete") is CONCRETE_USE_CASE
    fetch_uci_snapshot(dataset_id=165, snapshot_dir=tmp_path / "raw")
    prepare_uci_snapshot(
        snapshot_dir=tmp_path / "raw",
        output_path=tmp_path / "prepared.parquet",
        use_case=CONCRETE_USE_CASE,
        deduplicate=True,
    )
    prepared = pd.read_parquet(tmp_path / "prepared.parquet")
    assert prepared["concrete_compressive_strength"].tolist() == [33.25, 12.5]
