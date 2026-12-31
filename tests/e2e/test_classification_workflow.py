"""End-to-end tabular classification through manifest-backed serving."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlkit.config.settings import RuntimeSettings
from mlkit.data import normalize_strings
from mlkit.serving.api import create_app
from mlkit.tracking.manifest import TrainingManifest
from mlkit.use_cases import UseCase
from tests.e2e import train_tabular_workflow


@pytest.mark.e2e
def test_classification_serves_the_manifest_model(
    workflow_settings: RuntimeSettings,
    random_use_case: UseCase,
    generated_training_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = generated_training_df.copy()
    rows.columns = normalize_strings(rows.columns)
    manifest_path = train_tabular_workflow(
        settings=workflow_settings,
        use_case=random_use_case,
        rows=rows,
        model_alias="dt",
        model_params={"max_depth": 2},
        register_model=True,
    )
    manifest = TrainingManifest.read(manifest_path)
    assert manifest.model.model_version is not None
    monkeypatch.setenv("MODEL_MANIFEST", str(manifest_path))
    heldout = pd.read_parquet(workflow_settings.data_dir / "splits/e2e_test.parquet")
    features = heldout.loc[:, list(random_use_case.feature_columns)].to_dict("records")[
        0
    ]
    with TestClient(create_app(random_use_case)) as client:
        assert client.get("/ready").status_code == 200
        response = client.post("/predict", json=features)

    assert response.status_code == 200
    prediction = response.json()
    assert set(prediction) == {
        random_use_case.event_time_column,
        "predicted_value",
        "predicted_probabilities",
        "metadata",
    }
    probabilities = prediction["predicted_probabilities"]
    assert set(probabilities) == {str(label) for label in random_use_case.class_labels}
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert prediction["predicted_value"] in random_use_case.class_labels
    assert prediction["metadata"]["model_version"] == manifest.model.model_version
    assert prediction["metadata"]["model_reference"]["model_uri"] == (
        manifest.model.model_reference.model_uri
    )
