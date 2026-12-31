"""Tests for Parkinson's telemonitoring."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _case_support import (
    parkinsons_record as _record,
)
from sklearn.tree import DecisionTreeRegressor
from use_cases.parkinsons import PARKINSONS_USE_CASE

from mlkit.config import RuntimeSettings, ServingSettings
from mlkit.data.splitting import create_data_splits
from mlkit.data.uci import prepare_uci_snapshot
from mlkit.models.pipelines import build_model_pipeline
from mlkit.serving.serve_samples import load_sample_data
from mlkit.training.cross_validation import make_cv_splits

pytestmark = pytest.mark.usecase


@pytest.mark.integration
def test_parkinsons_preparation_group_split_and_api_sample(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = 60
    features = pd.DataFrame([_record()] * rows).rename(
        columns={"jitter_pct": "Jitter(%)"}
    )
    features.to_parquet(raw / "features.parquet")
    pd.DataFrame({"subject#": [i // 3 + 1 for i in range(rows)]}).to_parquet(
        raw / "ids.parquet"
    )
    pd.DataFrame(
        {"motor_UPDRS": np.arange(rows), "total_UPDRS": np.arange(rows) + 1}
    ).to_parquet(raw / "targets.parquet")
    prepared_path = tmp_path / "prepared.parquet"
    prepare_uci_snapshot(
        raw,
        prepared_path,
        use_case=PARKINSONS_USE_CASE,
        select_target="total_updrs",
        column_renames={"subject#": "subject_id", "jitter%": "jitter_pct"},
    )
    prepared = pd.read_parquet(prepared_path)
    assert "motor_updrs" not in prepared
    assert "subject_id" not in PARKINSONS_USE_CASE.feature_columns
    create_data_splits(
        PARKINSONS_USE_CASE, prepared, settings=RuntimeSettings(data_dir=tmp_path)
    )
    parts = [
        pd.read_parquet(tmp_path / "splits" / f"default_{name}.parquet")
        for name in ("fit", "validation", "test", "monitoring")
    ]
    assert all(
        set(a.subject_id).isdisjoint(b.subject_id) for a, b in combinations(parts, 2)
    )
    for train, validation in make_cv_splits(PARKINSONS_USE_CASE, parts[0], n_splits=4):
        assert set(parts[0].iloc[train].subject_id).isdisjoint(
            parts[0].iloc[validation].subject_id
        )
    features = parts[0].loc[:, list(PARKINSONS_USE_CASE.feature_columns)]
    pipeline = build_model_pipeline(
        DecisionTreeRegressor(random_state=42),
        PARKINSONS_USE_CASE.build_feature_builder(),
    )
    pipeline.fit(features, parts[0].total_updrs)
    assert np.isfinite(pipeline.predict(features)).all()
    sample = load_sample_data(
        PARKINSONS_USE_CASE,
        ServingSettings(data_dir=tmp_path),
        input_parquet="splits/default_monitoring.parquet",
        sample_size=2,
        drop_columns=["subject_id", "total_updrs"],
    )
    assert set(sample.columns) == set(PARKINSONS_USE_CASE.feature_columns)
