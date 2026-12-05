"""Tests for the UCI RT-IoT2022 multiclass use case."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from use_cases.iot_network import IOT_NETWORK_USE_CASE, IotnwInputFeatures
from use_cases.iot_network.features import CATEGORICAL_COLUMNS, IotnwFeatureBuilder

from mlkit.config import RuntimeSettings
from mlkit.config.loader import load_config
from mlkit.data.splitting import create_data_splits
from mlkit.data.uci import prepare_uci_snapshot
from mlkit.monitoring.core import _event_log_to_df, build_monitoring_report
from mlkit.serving import api
from mlkit.serving.model_loader import LoadedModel, ModelMetadata
from mlkit.serving.predictor import Predictor
from mlkit.training.model_training import train_model
from mlkit.use_cases import get_use_case

LABELS = (
    "ARP_poisioning",
    "DDOS_Slowloris",
    "DOS_SYN_Hping",
    "MQTT_Publish",
    "Metasploit_Brute_Force_SSH",
    "NMAP_FIN_SCAN",
    "NMAP_OS_DETECTION",
    "NMAP_TCP_scan",
    "NMAP_UDP_SCAN",
    "NMAP_XMAS_TREE_SCAN",
    "Thing_Speak",
    "Wipro_bulb",
)


def _record() -> dict[str, int | float | str]:
    values: dict[str, int | float | str] = {}
    for name, field in IotnwInputFeatures.model_fields.items():
        if field.annotation is int:
            values[name] = 1
        elif field.annotation is float:
            values[name] = 1.25
        else:
            values[name] = "tcp" if name == "proto" else "-"
    return values


def _frame(rows_per_class: int) -> pd.DataFrame:
    rows = len(LABELS) * rows_per_class
    rng = np.random.default_rng(42)
    frame = pd.DataFrame([_record()] * rows)
    frame["id_orig_p"] = rng.integers(1, 65536, rows)
    frame["flow_duration"] = rng.uniform(0.01, 5, rows)
    frame["proto"] = rng.choice(["tcp", "udp"], rows)
    frame["service"] = rng.choice(["-", "dns", "mqtt"], rows)
    frame["attack_type"] = np.arange(rows) % len(LABELS)
    return frame


@pytest.mark.usecase
@pytest.mark.integration
def test_contract_registration() -> None:
    assert get_use_case("iot_network") is IOT_NETWORK_USE_CASE


@pytest.mark.usecase
@pytest.mark.integration
def test_snapshot_mapping(tmp_path: Path) -> None:
    assert len(IOT_NETWORK_USE_CASE.feature_columns) == 83
    source = (
        _frame(1)
        .drop(columns="attack_type")
        .rename(
            columns={
                "id_orig_p": "id.orig_p",
                "id_resp_p": "id.resp_p",
                "flow_fin_flag_count": "flow_FIN_flag_count",
                "fwd_pkts_payload_avg": "fwd_pkts_payload.avg",
            }
        )
    )
    source.to_parquet(tmp_path / "features.parquet")
    pd.DataFrame({"id": range(len(LABELS))}).to_parquet(tmp_path / "ids.parquet")
    pd.DataFrame({"Attack_type": LABELS}).to_parquet(tmp_path / "targets.parquet")
    mapping = {"attack_type": dict(zip(LABELS, range(len(LABELS))))}
    prepare_uci_snapshot(
        tmp_path,
        tmp_path / "prepared.parquet",
        use_case=IOT_NETWORK_USE_CASE,
        target_mappings=mapping,
    )
    prepared = pd.read_parquet(tmp_path / "prepared.parquet")
    assert prepared["attack_type"].tolist() == list(range(len(LABELS)))
    assert (
        "id" not in IOT_NETWORK_USE_CASE.feature_columns
        and "attack_type" not in IOT_NETWORK_USE_CASE.feature_columns
    )
    assert prepared["fwd_pkts_payload_avg"].iloc[0] == 1.25

    pd.DataFrame({"Attack_type": ["unknown"] * len(LABELS)}).to_parquet(
        tmp_path / "targets.parquet"
    )
    with pytest.raises(ValueError, match="unmapped"):
        prepare_uci_snapshot(
            tmp_path,
            tmp_path / "prepared.parquet",
            use_case=IOT_NETWORK_USE_CASE,
            target_mappings=mapping,
        )


@pytest.mark.usecase
@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("proto", None),
        ("service", 42),
        ("id_orig_p", 1.5),
        ("flow_duration", float("inf")),
        ("fwd_iat_avg", float("nan")),
    ],
)
def test_schema_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        IotnwInputFeatures.model_validate(_record() | {field: value})


@pytest.mark.usecase
@pytest.mark.integration
def test_schema_and_builder_accept_new_categories_without_mutation() -> None:
    record = _record() | {"proto": "new-protocol", "service": "-"}
    assert IotnwInputFeatures.model_validate(record).service == "-"
    with pytest.raises(ValidationError):
        IotnwInputFeatures.model_validate(
            {k: v for k, v in record.items() if k != "proto"}
        )
    source = pd.DataFrame([record])
    original = source.copy()
    result = IotnwFeatureBuilder().fit_transform(source)
    pd.testing.assert_frame_equal(source, original)
    assert all(
        isinstance(result[name].dtype, pd.CategoricalDtype)
        for name in CATEGORICAL_COLUMNS
    )
    assert pd.api.types.is_numeric_dtype(result["fwd_iat_avg"])


@pytest.mark.usecase
@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:'future.no_silent_downcasting' is deprecated",
    "ignore:The resulting number of chunks is too low.",
)
def test_multiclass_training_api_and_monitoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = RuntimeSettings(data_dir=tmp_path)
    create_data_splits(
        IOT_NETWORK_USE_CASE,
        _frame(40),
        split_name="s",
        settings=settings,
        validation_fraction=0.1,
        test_fraction=0.2,
        monitoring_fraction=0.1,
    )
    fit, validation, test, monitoring = [
        pd.read_parquet(tmp_path / f"splits/s_{part}.parquet")
        for part in ("fit", "validation", "test", "monitoring")
    ]
    for part in (fit, test, monitoring):
        assert set(part["attack_type"]) == set(range(12))
    config, _ = load_config(
        Path(__file__).resolve().parents[3] / "pipeline/iot_network/params.yaml"
    )
    result = train_model(IOT_NETWORK_USE_CASE, config, fit, validation, test)
    assert result.threshold is None
    assert np.isfinite(result.metrics["roc_auc"])
    loaded = LoadedModel(
        result.trained_pipeline,
        ModelMetadata("iot_network", None, 1, None),
        IOT_NETWORK_USE_CASE,
    )
    reference = Predictor(loaded).predict_batch(test)
    assert all(f"predicted_probability_{c}" in reference for c in range(12))
    assert "predicted_probability" not in reference and "threshold" not in reference

    serving = SimpleNamespace(
        model_manifest=None,
        model_version=None,
        model_name="iot_network",
        prediction_log_path=tmp_path / "predictions.jsonl",
        error_log_path=tmp_path / "errors.jsonl",
        log_features=True,
        request_id_header="X-Request-ID",
    )
    monkeypatch.setattr(api, "ServingSettings", lambda: serving)
    monkeypatch.setattr(api, "load_model", lambda **_: loaded)
    records = monitoring.drop(columns="attack_type").to_dict("records")
    records[0]["service"] = "previously-unseen"
    with TestClient(api.create_app(IOT_NETWORK_USE_CASE)) as client:
        for record in records:
            response = client.post(
                "/predict", json=record, params={"timestamp": "2026-11-01T00:00:00"}
            )
            assert response.status_code == 200
            assert set(response.json()["predicted_probabilities"]) == {
                str(c) for c in range(12)
            }
    events = _event_log_to_df(
        serving.prediction_log_path, "prediction", IOT_NETWORK_USE_CASE
    )
    assert (
        len(
            json.loads(serving.prediction_log_path.read_text().splitlines()[0])[
                "predicted_probabilities"
            ]
        )
        == 12
    )
    report = build_monitoring_report(
        reference, events, use_case=IOT_NETWORK_USE_CASE, drift=True
    )
    assert not report.summary.empty
    assert "predicted_class_11_rate" in report.summary
