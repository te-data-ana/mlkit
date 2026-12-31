import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import BaseModel, ValidationError, field_validator

from mlkit import cli
from mlkit.data.uci import prepare_uci_snapshot
from mlkit.models import IdentityFeatureBuilder
from mlkit.use_cases import UseCase
from tests.support.integration_cases import write_snapshot as _write_snapshot

pytestmark = pytest.mark.integration


@pytest.mark.usefixtures("isolated_cli_environment")
def test_uci_cli_includes_other_column(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=pd.DataFrame({"x": [1]}),
            targets=pd.DataFrame({"y": [2]}),
            ids=None,
            original=pd.DataFrame({"x": [1], "y": [2], "color": ["red"]}),
        ),
        variables=pd.DataFrame({"name": ["color"], "role": ["Other"]}),
        metadata={},
    )
    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=lambda **_: dataset)
    )
    cli.main(
        [
            "fetch-and-prepare-uci",
            "--dataset-id",
            "186",
            "--snapshot-dir",
            str(tmp_path / "snapshot"),
            "--output-path",
            str(tmp_path / "prepared.parquet"),
            "--include-other",
            "color",
        ]
    )
    assert pd.read_parquet(tmp_path / "prepared.parquet")["color"].tolist() == ["red"]


def test_prepare_uci_preserves_multiple_arbitrary_targets(tmp_path: Path) -> None:
    _write_snapshot(
        directory=tmp_path,
        features=pd.DataFrame({"PetalLength": [1.1, 2.2], "ExtraValue": ["a", "b"]}),
        targets=pd.DataFrame(
            {"SpeciesName": ["setosa", "virginica"], "Score": [1.5, None]}
        ),
    )
    output = tmp_path / "out" / "prepared.parquet"
    prepare_uci_snapshot(tmp_path, output)
    result = pd.read_parquet(output)
    expected = pd.DataFrame(
        {
            "petal_length": [1.1, 2.2],
            "extra_value": ["a", "b"],
            "species_name": ["setosa", "virginica"],
            "score": [1.5, None],
        }
    )
    pd.testing.assert_frame_equal(result, expected)


def test_prepare_uci_selects_target_renames_and_parses_dates(tmp_path: Path) -> None:
    _write_snapshot(
        directory=tmp_path,
        features=pd.DataFrame({"Jitter(%)": [0.2], "date": ["1/3/2015"]}),
        targets=pd.DataFrame({"motor_UPDRS": [1.0], "total_UPDRS": [2.0]}),
    )
    pd.DataFrame({"subject#": [1]}).to_parquet(tmp_path / "ids.parquet")
    output = tmp_path / "prepared.parquet"
    prepare_uci_snapshot(
        tmp_path,
        output,
        select_target="total_updrs",
        column_renames={"jitter%": "jitter_pct", "subject#": "subject_id"},
        date_columns={"date": "%m/%d/%Y"},
    )
    result = pd.read_parquet(output)
    assert set(result.columns) == {"jitter_pct", "date", "subject_id", "total_updrs"}
    assert result.loc[0, "date"] == pd.Timestamp("2015-01-03")
    assert list(pd.read_parquet(tmp_path / "targets.parquet").columns) == [
        "motor_UPDRS",
        "total_UPDRS",
    ]


@pytest.mark.parametrize("with_use_case", [False, True])
def test_prepare_uci_deduplicates_using_ids(
    tmp_path: Path, with_use_case: bool
) -> None:
    class Features(BaseModel):
        value: int

    use_case = UseCase(
        name="example",
        description="Example use case",
        task="classification",
        target_column="label",
        time_column=None,
        split_strategy="stratified_random",
        feature_schema=Features,
        feature_builder_factory=IdentityFeatureBuilder,
    )
    _write_snapshot(
        tmp_path, pd.DataFrame({"Value": [5, 5, 5]}), pd.DataFrame({"Label": [1, 1, 1]})
    )
    pd.DataFrame({"ID": [10, 11, 10]}).to_parquet(tmp_path / "ids.parquet")
    output = tmp_path / "prepared.parquet"
    prepare_uci_snapshot(
        tmp_path, output, use_case=use_case if with_use_case else None, deduplicate=True
    )
    expected = {"value": [5, 5], "label": [1, 1]}
    if not with_use_case:
        expected["id"] = [10, 11]
    assert pd.read_parquet(output).to_dict("list") == expected


def test_prepare_uci_maps_labels_and_validates_use_case(tmp_path: Path) -> None:
    class Features(BaseModel):
        petal_length: float

    use_case = UseCase(
        name="flowers",
        description="Flowers use case",
        task="classification",
        target_column="species",
        time_column=None,
        split_strategy="stratified_random",
        feature_schema=Features,
        feature_builder_factory=IdentityFeatureBuilder,
    )
    _write_snapshot(
        directory=tmp_path,
        features=pd.DataFrame({"PetalLength": [1.1, 2.2], "Ignored": [5, 6]}),
        targets=pd.DataFrame({"Species": ["setosa", "versicolor"]}),
    )
    output = tmp_path / "prepared.parquet"
    prepare_uci_snapshot(
        snapshot_dir=tmp_path,
        output_path=output,
        target_mappings={"species": {"setosa": 0, "versicolor": 1}},
        use_case=use_case,
    )
    result = pd.read_parquet(output)
    assert result.columns.tolist() == ["petal_length", "species"]
    assert result["species"].tolist() == [0, 1]

    _write_snapshot(
        directory=tmp_path,
        features=pd.DataFrame({"PetalLength": [1.1, 2.2]}),
        targets=pd.DataFrame({"Species": [0, 1], "Score": [2, 3]}),
    )
    with pytest.raises(ValueError, match="requires one target"):
        prepare_uci_snapshot(
            snapshot_dir=tmp_path, output_path=output, use_case=use_case
        )


@pytest.mark.parametrize("with_use_case", [False, True])
@pytest.mark.parametrize("deduplicate", [False, True])
def test_prepare_uci_deduplicates_source_before_mapping_and_filtering(
    tmp_path: Path, with_use_case: bool, deduplicate: bool
) -> None:
    class Features(BaseModel):
        value: int

    use_case = UseCase(
        name="example",
        description="Example use case",
        task="classification",
        target_column="label",
        time_column=None,
        split_strategy="stratified_random",
        feature_schema=Features,
        feature_builder_factory=IdentityFeatureBuilder,
    )
    features = pd.DataFrame({"Value": [1] * 5, "Ignored": ["a", "a", "b", "a", "a"]})
    targets = pd.DataFrame({"Label": ["a", "a", "a", "b", "c"]})
    _write_snapshot(tmp_path, features, targets)
    output = tmp_path / "prepared.parquet"
    prepare_uci_snapshot(
        tmp_path,
        output,
        target_mappings={"label": {"a": 0, "b": 0, "c": 1}},
        use_case=use_case if with_use_case else None,
        deduplicate=deduplicate,
    )
    result = pd.read_parquet(output)
    assert result["label"].tolist() == (
        [0, 0, 0, 1] if deduplicate else [0, 0, 0, 0, 1]
    )
    assert ("ignored" in result.columns) is not with_use_case
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "features.parquet"), features
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "targets.parquet"), targets
    )


def test_prepare_uci_validates_all_rows_before_deduplicating(tmp_path: Path) -> None:
    calls = 0

    class Features(BaseModel):
        value: int

        @field_validator("value")
        @classmethod
        def reject_second_row(cls, value: int) -> int:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("second row rejected")
            return value

    use_case = UseCase(
        name="example",
        description="Example use case",
        task="classification",
        target_column="label",
        time_column=None,
        split_strategy="stratified_random",
        feature_schema=Features,
        feature_builder_factory=IdentityFeatureBuilder,
    )
    _write_snapshot(
        tmp_path, pd.DataFrame({"Value": [1, 1]}), pd.DataFrame({"Label": [0, 0]})
    )
    with pytest.raises(ValidationError, match="second row rejected"):
        prepare_uci_snapshot(
            tmp_path, tmp_path / "prepared.parquet", use_case=use_case, deduplicate=True
        )
    assert not (tmp_path / "prepared.parquet").exists()


def test_prepare_uci_deduplicates_across_validation_chunks(tmp_path: Path) -> None:
    class Features(BaseModel):
        value: int

    use_case = UseCase(
        name="example",
        description="Example use case",
        task="classification",
        target_column="label",
        time_column=None,
        split_strategy="stratified_random",
        feature_schema=Features,
        feature_builder_factory=IdentityFeatureBuilder,
    )
    _write_snapshot(
        tmp_path,
        pd.DataFrame({"Value": [*range(10_000), 0]}),
        pd.DataFrame({"Label": [0] * 10_001}),
    )
    output = tmp_path / "prepared.parquet"
    prepare_uci_snapshot(tmp_path, output, use_case=use_case, deduplicate=True)
    assert pd.read_parquet(output)["value"].tolist() == list(range(10_000))


@pytest.mark.usefixtures("isolated_cli_environment")
def test_uci_cli_fetches_then_prepares_with_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    called: list[int] = []
    dataset = SimpleNamespace(
        data=SimpleNamespace(
            features=pd.DataFrame({"Value": [1, 2]}),
            targets=pd.DataFrame({"Label": ["yes", "no"]}),
            ids=None,
        ),
        metadata={"uci_id": 967},
        variables=pd.DataFrame({"name": ["Value", "Label"]}),
    )

    def fake_fetch(*, id: int) -> SimpleNamespace:
        called.append(id)
        return dataset

    monkeypatch.setitem(
        sys.modules, "ucimlrepo", SimpleNamespace(fetch_ucirepo=fake_fetch)
    )
    snapshot = tmp_path / "snapshot"
    output = tmp_path / "prepared.parquet"
    cli.main(
        [
            "fetch-and-prepare-uci",
            "--dataset-id",
            "967",
            "--snapshot-dir",
            str(snapshot),
            "--output-path",
            str(output),
            "--map-target",
            "label",
            '"yes"',
            "1",
            "--map-target",
            "label",
            '"no"',
            "0",
        ],
    )
    assert called == [967]
    assert pd.read_parquet(snapshot / "targets.parquet")["Label"].tolist() == [
        "yes",
        "no",
    ]
    assert pd.read_parquet(output)["label"].tolist() == [1, 0]
    assert (snapshot / "metadata.json").exists()
