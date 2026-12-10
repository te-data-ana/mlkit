"""Tests for the concrete regression contract."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError
from use_cases.concrete import CONCRETE_USE_CASE, ConcreteInputFeatures

from mlkit.data.uci import fetch_uci_snapshot, prepare_uci_snapshot
from mlkit.use_cases import get_use_case


def _record() -> dict[str, float]:
    return {
        "cement": 540.0,
        "blast_furnace_slag": 142.5,
        "fly_ash": 0.0,
        "water": 162.0,
        "superplasticizer": 2.5,
        "coarse_aggregate": 1040.0,
        "fine_aggregate": 676.0,
        "age": 28,
    }


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("blast_furnace_slag", -1.0),
        ("water", float("nan")),
        ("cement", float("inf")),
        ("age", 0),
        ("age", 1.5),
    ],
)
def test_concrete_invalid_features(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        ConcreteInputFeatures.model_validate(_record() | {field: value})


@pytest.mark.usecase
@pytest.mark.unit
def test_concrete_fractional_slag_and_continuous_target() -> None:
    df = pd.DataFrame([_record() | {"concrete_compressive_strength": 33.25}])
    result = CONCRETE_USE_CASE.validate(df)
    assert result.loc[0, "blast_furnace_slag"] == 142.5
    assert result.loc[0, "concrete_compressive_strength"] == 33.25
    missing = _record()
    del missing["cement"]
    with pytest.raises(ValidationError):
        ConcreteInputFeatures.model_validate(missing)
    for target in (-1, 0, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            CONCRETE_USE_CASE.validate(
                pd.DataFrame([_record() | {"concrete_compressive_strength": target}])
            )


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
