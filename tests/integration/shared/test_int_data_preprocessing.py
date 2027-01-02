"""Test data preprocessing integration behavior."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import BaseModel

from mlkit import cli
from mlkit.data.manipulation import (
    preprocess_raw_data,
)
from mlkit.models import IdentityFeatureBuilder
from mlkit.use_cases import UseCase


@pytest.mark.usefixtures("synthetic_use_case_registry")
def test_preprocess_raw_data_creates_output_file(
    binary_use_case: UseCase,
    generated_training_csv: Path,
    tmp_path: Path,
) -> None:
    output_path = preprocess_raw_data(
        input_csv=generated_training_csv.name,
        output_csv="processed.csv",
        start_date="2024-01-01",
        end_date="2024-12-01",
        data_dir=tmp_path,
        use_case=binary_use_case,
    )

    assert output_path.exists()

    result = pd.read_csv(output_path)

    assert "reference_date" in result.columns
    assert result["customer_id"].tolist() == list(range(1001, 1013))


@pytest.mark.parametrize("deduplicate", [False, True])
@pytest.mark.usefixtures("isolated_cli_environment")
def test_prepare_data_cli_deduplicates_source_rows_only_when_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, deduplicate: bool
) -> None:
    from mlkit import data
    from mlkit.data import storage

    class Features(BaseModel):
        value: int

    use_case = UseCase(
        name="example",
        description="Example use case",
        task="classification",
        target_column="label",
        time_column="timestamp",
        feature_schema=Features,
        feature_builder_factory=IdentityFeatureBuilder,
    )
    source = pd.DataFrame(
        {
            "value": ["1", "1", "1", "1", "01"],
            "label": [0, 0, 0, 1, 0],
            "ignored": ["a", "a", "b", "a", "a"],
        },
        index=[2, 2, 3, 4, 5],
    )
    written: list[pd.DataFrame] = []
    monkeypatch.setattr(
        cli, "RuntimeSettings", lambda: SimpleNamespace(data_dir=tmp_path)
    )
    monkeypatch.setattr(data, "load_raw_data", lambda **kwargs: source)
    monkeypatch.setattr(
        storage, "write_parquet_dataset", lambda **kwargs: written.append(kwargs["df"])
    )
    monkeypatch.setattr("mlkit.use_cases.get_use_case", lambda name: use_case)

    args = ["prepare-data", "--input_csv", "input.csv", "--use_case", "example"]
    if deduplicate:
        args.append("--deduplicate")
    cli.main(args)

    assert len(written) == 1
    result = written[0]
    assert result["label"].tolist() == (
        [0, 0, 1, 0] if deduplicate else [0, 0, 0, 1, 0]
    )
    assert result.index.tolist() == ([2, 3, 4, 5] if deduplicate else [2, 2, 3, 4, 5])
    assert result["value"].tolist() == [1] * len(result)
    assert "ignored" not in result.columns
