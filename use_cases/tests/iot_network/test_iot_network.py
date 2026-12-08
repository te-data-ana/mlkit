"""Tests for the UCI RT-IoT2022 multiclass use case."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.tree import DecisionTreeClassifier
from use_cases.iot_network import IOT_NETWORK_USE_CASE, IotnwInputFeatures
from use_cases.iot_network.features import CATEGORICAL_COLUMNS, IotnwFeatureBuilder

from mlkit.data.uci import prepare_uci_snapshot
from mlkit.models.pipelines import build_model_pipeline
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
def test_pipeline_accepts_previously_unseen_service() -> None:
    frame = IOT_NETWORK_USE_CASE.validate(_frame(3))
    pipeline = build_model_pipeline(
        model=DecisionTreeClassifier(random_state=42),
        feature_builder=IotnwFeatureBuilder(),
    )
    pipeline.fit(frame.drop(columns="attack_type"), frame["attack_type"])
    unseen = pd.DataFrame([_record() | {"service": "previously-unseen"}])
    unseen = IOT_NETWORK_USE_CASE.validate(unseen)
    assert np.isfinite(pipeline.predict_proba(unseen)).all()
