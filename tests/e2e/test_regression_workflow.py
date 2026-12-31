"""End-to-end tabular regression through manifest-backed batch scoring."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from mlkit import cli
from mlkit.config.settings import RuntimeSettings
from mlkit.tracking.manifest import TrainingManifest
from mlkit.use_cases import UseCase
from tests.e2e import train_tabular_workflow


@pytest.mark.e2e
def test_regression_scores_held_out_rows_from_the_logged_model(
    workflow_settings: RuntimeSettings,
    regression_use_case: UseCase,
    regression_data_factory: Callable[[int], pd.DataFrame],
) -> None:
    manifest_path = train_tabular_workflow(
        settings=workflow_settings,
        use_case=regression_use_case,
        rows=regression_data_factory(36),
        model_alias="linreg",
        model_params={},
        register_model=False,
    )
    manifest = TrainingManifest.read(manifest_path)
    assert manifest.model.model_version is None

    data_dir = workflow_settings.data_dir
    heldout = pd.read_parquet(data_dir / "splits/e2e_test.parquet")
    features = heldout.loc[:, list(regression_use_case.feature_columns)]
    features.to_parquet(data_dir / "heldout.parquet", index=False)
    cli.main(
        [
            "batch-predict",
            "--use_case",
            regression_use_case.name,
            "--input_dataset",
            "heldout.parquet",
            "--output_dataset",
            "predictions",
            "--model_manifest",
            str(manifest_path),
        ]
    )

    scored = pd.read_parquet(data_dir / "predictions")
    assert set(scored.columns) == set(features.columns) | {
        "predicted_value",
        "model_version",
    }
    pd.testing.assert_frame_equal(scored.loc[:, features.columns], features)
    np.testing.assert_allclose(
        scored["predicted_value"],
        heldout[regression_use_case.target_column],
        rtol=0,
        atol=1e-8,
    )
    assert scored["model_version"].isna().all()
