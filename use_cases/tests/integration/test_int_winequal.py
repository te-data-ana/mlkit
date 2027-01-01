"""Tests for the wine quality regression use case."""

import sys
from pathlib import Path
from types import SimpleNamespace

import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from _case_support import (
    winequal_record as _record,
)
from sklearn.ensemble import RandomForestRegressor
from use_cases.winequal import WINEQUAL_USE_CASE

from mlkit.config import load_config
from mlkit.data.uci import fetch_uci_snapshot, prepare_uci_snapshot
from mlkit.models import build_model_pipeline

ROOT = Path(__file__).resolve().parents[3]


def test_uci_snapshot_includes_color_and_deduplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _record()
    del row["color"]
    row["pH"] = row.pop("p_h")
    features = pd.DataFrame([row, row, row])
    targets = pd.DataFrame({"quality": [5, 5, 5]})
    original = features.assign(
        quality=targets["quality"], color=["red", "red", "white"]
    )
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=features, targets=targets, ids=None, original=original
        ),
        variables=pd.DataFrame(
            [{"name": name, "role": "Feature"} for name in features.columns]
            + [
                {"name": "quality", "role": "Target"},
                {"name": "color", "role": "Other"},
            ]
        ),
        metadata={},
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    fetch_uci_snapshot(186, tmp_path / "raw", include_other=["color"])
    prepare_uci_snapshot(
        tmp_path / "raw",
        tmp_path / "prepared.parquet",
        use_case=WINEQUAL_USE_CASE,
        deduplicate=True,
    )
    result = pd.read_parquet(tmp_path / "prepared.parquet")
    assert result["color"].tolist() == ["red", "white"]
    assert result["p_h"].tolist() == [3.51, 3.51]


def test_target_transform_survives_model_reload(tmp_path: Path) -> None:
    config, _ = load_config(ROOT / "pipeline/winequal/params.yaml")
    rows = pd.DataFrame(
        [
            _record() | {"color": "red" if i % 2 else "white", "alcohol": 8.0 + i / 10}
            for i in range(12)
        ]
    )
    model = build_model_pipeline(
        RandomForestRegressor(n_estimators=5, random_state=42),
        WINEQUAL_USE_CASE.build_feature_builder(),
        target_transform=config.target_transform,
    ).fit(rows, np.arange(12) % 11)
    predictions = model.predict(rows)
    assert np.all((0 <= predictions) & (predictions <= 10))
    np.testing.assert_array_equal(predictions, np.rint(predictions))
    path = tmp_path / "model"
    mlflow.sklearn.save_model(
        model,
        str(path),
        serialization_format="skops",
        skops_trusted_types=[
            "mlkit.models.features.IdentityFeatureBuilder",
            "mlkit.models.target_transform.TargetTransformer",
            "sklearn.compose._column_transformer.make_column_selector",
            "sklearn.tree._tree.Tree",
            "numpy.dtype",
            "numpy.number",
        ],
    )
    loaded = mlflow.sklearn.load_model(str(path))
    reloaded_predictions = loaded.predict(rows)
    np.testing.assert_array_equal(reloaded_predictions, predictions)
    assert np.all((0 <= reloaded_predictions) & (reloaded_predictions <= 10))
    np.testing.assert_array_equal(reloaded_predictions, np.rint(reloaded_predictions))
