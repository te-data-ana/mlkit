"""Tests for the UCI bicycle rental regression use case."""

import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _case_support import (
    bikerent_record as _record,
)
from sklearn.tree import DecisionTreeRegressor
from use_cases.bikerent import (
    BIKERENT_USE_CASE,
    BikerentFeatureBuilder,
)

from mlkit.config import RuntimeSettings
from mlkit.data.splitting import create_split
from mlkit.data.uci import fetch_uci_snapshot, prepare_uci_snapshot
from mlkit.models.pipelines import build_model_pipeline
from mlkit.training.cross_validation import make_cv_splits
from mlkit.use_cases import get_use_case

pytestmark = pytest.mark.usecase


@pytest.mark.integration
def test_builder_and_regression_pipeline() -> None:
    frame = pd.DataFrame([_record() | {"hr": hour} for hour in range(6)])
    original = frame.copy()
    builder = BikerentFeatureBuilder()
    result = builder.fit_transform(frame)
    pd.testing.assert_frame_equal(frame, original)
    assert all(
        isinstance(result[column].dtype, pd.CategoricalDtype)
        for column in BIKERENT_USE_CASE.categorical_columns
    )
    assert pd.api.types.is_numeric_dtype(result["temp"])
    pipeline = build_model_pipeline(
        model=DecisionTreeRegressor(random_state=42), feature_builder=builder
    )
    pipeline.fit(frame, np.arange(len(frame)))
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    assert "hr_0" in names
    assert "temp" in names
    assert np.isfinite(pipeline.predict(frame)).all()


@pytest.mark.integration
def test_uci_snapshot_and_temporal_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [
        _record() | {"hr": hour, "dteday": str(date.date())}
        for date in pd.date_range("2011-01-01", periods=20)
        for hour in (8, 9)
    ]
    features = pd.DataFrame(records)
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=features,
            targets=pd.DataFrame({"cnt": np.arange(len(features))}),
            ids=pd.DataFrame({"instant": np.arange(1, len(features) + 1)}),
        ),
        variables=pd.DataFrame({"name": [*features.columns, "instant", "cnt"]}),
        metadata={"uci_id": 275},
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    assert get_use_case("bikerent") is BIKERENT_USE_CASE
    snapshot = tmp_path / "raw"
    fetch_uci_snapshot(dataset_id=275, snapshot_dir=snapshot)
    prepare_uci_snapshot(
        snapshot_dir=snapshot,
        output_path=tmp_path / "prepared.parquet",
        use_case=BIKERENT_USE_CASE,
        deduplicate=True,
    )
    prepared = pd.read_parquet(tmp_path / "prepared.parquet")
    assert set(prepared.columns) == {
        *BIKERENT_USE_CASE.feature_columns,
        "dteday",
        "cnt",
    }
    assert len(prepared) == 40
    assert pd.api.types.is_datetime64_any_dtype(prepared["dteday"])

    prepared.sample(frac=1, random_state=42).to_parquet(
        tmp_path / "prepared.parquet", index=False
    )
    create_split(
        BIKERENT_USE_CASE,
        dataset_name="prepared.parquet",
        split_name="temporal",
        settings=RuntimeSettings(data_dir=tmp_path),
    )
    parts = [
        pd.read_parquet(tmp_path / "splits" / f"temporal_{name}.parquet")
        for name in ("fit", "validation", "test", "monitoring")
    ]
    assert [len(part) for part in parts] == [28, 4, 4, 4]
    assert all(
        left["dteday"].max() < right["dteday"].min() for left, right in pairwise(parts)
    )
    for train, validation in make_cv_splits(BIKERENT_USE_CASE, parts[0], n_splits=3):
        assert (
            parts[0].iloc[train]["dteday"].max()
            < parts[0].iloc[validation]["dteday"].min()
        )
