"""Test UCI dataset utilities."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import BaseModel

from mlkit.data.uci import fetch_uci_snapshot, prepare_uci_snapshot
from mlkit.models import IdentityFeatureBuilder
from mlkit.use_cases import ForecastingUseCase, UseCase
from tests.support.data import write_snapshot
from tests.support.forecasting import forecast_preparation


def test_prepare_uci_forecast_rejects_empty_format(
    tmp_path: Path, forecast_case: ForecastingUseCase
) -> None:
    with pytest.raises(ValueError, match="nonempty"):
        forecast_preparation(time_format=" ")


def test_uci_snapshot_preserves_dataframes_and_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    features = pd.DataFrame({"Feature": [1, 2]})
    targets = pd.DataFrame({"target": [0, 1]})
    dataset = SimpleNamespace(
        data=SimpleNamespace(features=features, targets=targets, ids=None),
        metadata={"uci_id": 967},
        variables=pd.DataFrame({"name": ["Feature", "target"]}),
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    fetch_uci_snapshot(dataset_id=967, snapshot_dir=tmp_path)
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "features.parquet"), features
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "targets.parquet"), targets
    )
    assert '"uci_id": 967' in (tmp_path / "metadata.json").read_text()


def test_uci_snapshot_rejects_unaligned_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=pd.DataFrame({"x": [1]}, index=[1]),
            targets=pd.DataFrame({"y": [1]}, index=[2]),
            ids=None,
        )
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    with pytest.raises(ValueError, match="aligned"):
        fetch_uci_snapshot(dataset_id=967, snapshot_dir=tmp_path)


@pytest.mark.parametrize(
    "ids",
    [
        pd.DataFrame({"ID": [1]}, index=[1]),
        pd.DataFrame({"ID": [1, 2]}, index=[1, 2]),
        pd.DataFrame([[1, 2], [3, 4]], columns=["ID", "ID"]),
        "invalid",
    ],
)
def test_uci_snapshot_rejects_invalid_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ids: object
) -> None:
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=pd.DataFrame({"x": [1, 2]}),
            targets=pd.DataFrame({"y": [0, 1]}),
            ids=ids,
        )
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    with pytest.raises(ValueError, match="identifier"):
        fetch_uci_snapshot(dataset_id=891, snapshot_dir=tmp_path)
    assert not (tmp_path / "features.parquet").exists()


def test_uci_snapshot_replaces_stale_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ids = pd.DataFrame({"ID": [1, 2]})
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=pd.DataFrame({"x": [1, 2]}),
            targets=pd.DataFrame({"y": [0, 1]}),
            ids=ids,
        ),
        metadata={},
        variables=pd.DataFrame({"name": ["ID", "x", "y"]}),
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    fetch_uci_snapshot(891, tmp_path)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "ids.parquet"), ids)
    dataset.data.ids = None
    fetch_uci_snapshot(891, tmp_path)
    assert not (tmp_path / "ids.parquet").exists()


@pytest.mark.parametrize(
    ("columns", "role", "misaligned"),
    [
        (["color", "color"], "Other", False),
        (["color"], "Feature", False),
        (["missing"], "Other", False),
        (["color"], "Other", True),
    ],
)
def test_uci_snapshot_rejects_invalid_other_columns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    columns: list[str],
    role: str,
    misaligned: bool,
) -> None:
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=pd.DataFrame({"x": [1]}),
            targets=pd.DataFrame({"y": [2]}),
            ids=None,
            original=pd.DataFrame({"color": ["red"]}, index=[1 if misaligned else 0]),
        ),
        variables=pd.DataFrame({"name": ["color"], "role": [role]}),
        metadata={},
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    with pytest.raises(ValueError, match="Other"):
        fetch_uci_snapshot(186, tmp_path, include_other=columns)
    assert not (tmp_path / "features.parquet").exists()


@pytest.mark.parametrize(
    "options",
    [
        {"select_target": "missing"},
        {"column_renames": {"missing": "other"}},
        {"column_renames": {"value": "label"}},
        {"date_columns": {"value": ""}},
    ],
)
def test_prepare_uci_rejects_invalid_selection_and_renames(
    tmp_path: Path, options: dict[str, object]
) -> None:
    write_snapshot(
        directory=tmp_path,
        features=pd.DataFrame({"value": [1]}),
        targets=pd.DataFrame({"label": [1]}),
    )
    with pytest.raises(ValueError):
        prepare_uci_snapshot(tmp_path, tmp_path / "prepared.parquet", **options)


@pytest.mark.parametrize(
    ("ids", "error"),
    [
        ({"ID": [1]}, "aligned"),
        ({"IDValue": [1, 2], "ID Value": [3, 4]}, "unique"),
        ({"Value": [1, 2]}, "overlap"),
        ({"Label": [1, 2]}, "overlap"),
    ],
)
def test_prepare_uci_rejects_invalid_ids(
    tmp_path: Path, ids: dict[str, list[int]], error: str
) -> None:
    write_snapshot(
        tmp_path, pd.DataFrame({"Value": [5, 6]}), pd.DataFrame({"Label": [0, 1]})
    )
    pd.DataFrame(ids).to_parquet(tmp_path / "ids.parquet")
    with pytest.raises(ValueError, match=error):
        prepare_uci_snapshot(tmp_path, tmp_path / "prepared.parquet")
    assert not (tmp_path / "prepared.parquet").exists()


@pytest.mark.parametrize(
    ("features", "targets", "mapping", "error"),
    [
        ({"Value": [1, 2]}, {"Label": [0, 2]}, None, "must be among"),
        ({"Value": [1, 2]}, {"Label": [0, 2]}, {"label": {0: 1, 1: 0}}, "unmapped"),
        ({"Value": [1, 2], "Label": [0, 1]}, {"Label": [0, 1]}, None, "overlap"),
    ],
)
def test_prepare_uci_rejects_invalid_classification_snapshot_with_use_case(
    tmp_path: Path,
    features: dict[str, list[int]],
    targets: dict[str, list[int]],
    mapping: dict[str, dict[int, int]] | None,
    error: str,
) -> None:
    class Features(BaseModel):
        value: int

    use_case = UseCase(
        name="example",
        description="Synthetic classification case",
        task="classification",
        target_column="label",
        split_strategy="stratified_random",
        feature_schema=Features,
        feature_builder_factory=IdentityFeatureBuilder,
    )
    write_snapshot(tmp_path, pd.DataFrame(features), pd.DataFrame(targets))
    output = tmp_path / "prepared.parquet"
    with pytest.raises(ValueError, match=error):
        prepare_uci_snapshot(
            tmp_path, output, target_mappings=mapping, use_case=use_case
        )
    assert not output.exists()


@pytest.mark.parametrize(
    ("features", "targets", "mapping", "error"),
    [
        ({"Feature": [1, 2]}, {"Target": [0]}, None, "aligned"),
        ({"FeatureName": [1], "Feature Name": [2]}, {"Target": [0]}, None, "unique"),
        ({"Feature": [1]}, {"TargetName": [0], "Target Name": [1]}, None, "unique"),
        ({"Label": [1]}, {"label": [0]}, None, "overlap"),
        ({"Feature": [1]}, {"Target": [0]}, {"unknown": {0: 1}}, "Unknown"),
        ({"Feature": [1, 2]}, {"Target": [0, 2]}, {"target": {0: 1}}, "unmapped"),
        ({"Feature": [1, 2]}, {"Target": [0, None]}, {"target": {0: 1}}, "missing"),
        ({"Feature": [1]}, {"Target": [0]}, {"target": {0: None}}, "scalar"),
    ],
)
def test_prepare_uci_rejects_invalid_snapshots_and_mappings(
    tmp_path: Path,
    features: dict,
    targets: dict,
    mapping: dict | None,
    error: str,
) -> None:
    write_snapshot(tmp_path, pd.DataFrame(features), pd.DataFrame(targets))
    with pytest.raises(ValueError, match=error):
        prepare_uci_snapshot(
            tmp_path, tmp_path / "prepared.parquet", target_mappings=mapping
        )
    assert not (tmp_path / "prepared.parquet").exists()
