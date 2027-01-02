"""Test serving sample integration behavior."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from mlkit.config import ServingSettings
from mlkit.serving import serve_samples
from mlkit.use_cases import UseCase

pytestmark = [
    pytest.mark.usefixtures("synthetic_use_case_registry"),
]


def test_load_sample_data_from_parquet(
    binary_use_case: UseCase, tmp_path: Path, generated_training_df: pd.DataFrame
) -> None:
    use_case = replace(binary_use_case, index_column=None)
    source = generated_training_df.reset_index(drop=True)
    source.to_parquet(tmp_path / "input.parquet", index=False)
    settings = ServingSettings(data_dir=tmp_path)
    kwargs = {
        "use_case": use_case,
        "settings": settings,
        "input_csv": None,
        "input_parquet": "input.parquet",
        "sample_size": 5,
        "random_state": 42,
        "drop_columns": ["label"],
    }
    sample = serve_samples.load_sample_data(**kwargs)
    pd.testing.assert_frame_equal(sample, serve_samples.load_sample_data(**kwargs))
    assert len(sample) == 5
    assert "label" not in sample and "age" in sample
    with pytest.raises(ValueError, match="larger sample"):
        serve_samples.load_sample_data(**{**kwargs, "sample_size": len(source) + 1})
