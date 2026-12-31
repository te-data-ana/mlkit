from pathlib import Path

import pandas as pd
import pytest

from mlkit.data.manipulation import (
    preprocess_raw_data,
)
from mlkit.use_cases import UseCase

pytestmark = pytest.mark.usefixtures("synthetic_use_case_registry")


@pytest.mark.integration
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
