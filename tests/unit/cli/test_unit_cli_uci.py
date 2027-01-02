"""Test UCI dataset command-line behavior."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from mlkit import cli
from mlkit.data import uci


@pytest.mark.parametrize(
    "values",
    [
        ["label", "0", "1", "--map-target", "label", "0", "0"],
        ["label", "not-json", "1"],
        ["label", "null", "1"],
    ],
)
@pytest.mark.usefixtures("isolated_cli_environment")
def test_uci_cli_rejects_invalid_mappings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, values: list[str]
) -> None:
    fetch = pytest.fail
    monkeypatch.setattr(uci, "fetch_uci_snapshot", fetch)
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "fetch-and-prepare-uci",
                "--dataset-id",
                "967",
                "--snapshot-dir",
                str(tmp_path),
                "--output-path",
                str(tmp_path / "prepared.parquet"),
                "--map-target",
                *values,
            ],
        )
    assert exc.value.code == 2


@pytest.mark.usefixtures("isolated_cli_environment")
def test_uci_cli_resolves_use_case_before_fetch_and_preparation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import mlkit.use_cases

    use_case = SimpleNamespace(name="example")
    calls = []

    def resolve_use_case(name: str) -> SimpleNamespace:
        calls.append(("resolve", name))
        return use_case

    monkeypatch.setattr(mlkit.use_cases, "get_use_case", resolve_use_case)
    monkeypatch.setattr(
        uci,
        "fetch_uci_snapshot",
        lambda dataset_id, snapshot_dir: calls.append(
            ("fetch", dataset_id, snapshot_dir)
        ),
    )
    monkeypatch.setattr(
        uci,
        "prepare_uci_snapshot",
        lambda snapshot_dir, output_path, **kwargs: calls.append(
            ("prepare", snapshot_dir, output_path, kwargs)
        ),
    )
    output = tmp_path / "prepared.parquet"
    cli.main(
        [
            "fetch-and-prepare-uci",
            "--dataset-id",
            "42",
            "--snapshot-dir",
            str(tmp_path),
            "--output-path",
            str(output),
            "--use_case",
            "example",
            "--map-target",
            "label",
            "0",
            "1",
            "--deduplicate",
        ]
    )
    assert calls == [
        ("resolve", "example"),
        ("fetch", 42, tmp_path),
        (
            "prepare",
            tmp_path,
            output,
            {
                "target_mappings": {"label": {0: 1}},
                "use_case": use_case,
                "deduplicate": True,
                "select_target": None,
                "column_renames": {},
                "date_columns": {},
            },
        ),
    ]


@pytest.mark.usefixtures("isolated_cli_environment")
def test_uci_cli_rejects_unknown_use_case_before_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(uci, "fetch_uci_snapshot", pytest.fail)
    with pytest.raises(ValueError, match="Unknown use case"):
        cli.main(
            [
                "fetch-and-prepare-uci",
                "--dataset-id",
                "42",
                "--snapshot-dir",
                str(tmp_path),
                "--output-path",
                str(tmp_path / "prepared.parquet"),
                "--use_case",
                "nonexistent",
            ]
        )


@pytest.mark.usefixtures("isolated_cli_environment")
def test_uci_cli_does_not_prepare_if_fetch_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail_fetch(dataset_id: int, snapshot_dir: Path) -> None:
        raise RuntimeError("fetch failed")

    monkeypatch.setattr(uci, "fetch_uci_snapshot", fail_fetch)
    monkeypatch.setattr(uci, "prepare_uci_snapshot", pytest.fail)
    with pytest.raises(RuntimeError, match="fetch failed"):
        cli.main(
            [
                "fetch-and-prepare-uci",
                "--dataset-id",
                "42",
                "--snapshot-dir",
                str(tmp_path),
                "--output-path",
                str(tmp_path / "prepared.parquet"),
            ]
        )


@pytest.mark.usefixtures("isolated_cli_environment")
def test_uci_cli_propagates_preparation_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail_prepare(*args: object, **kwargs: object) -> None:
        raise ValueError("preparation failed")

    monkeypatch.setattr(uci, "fetch_uci_snapshot", lambda *args: None)
    monkeypatch.setattr(uci, "prepare_uci_snapshot", fail_prepare)
    with pytest.raises(ValueError, match="preparation failed"):
        cli.main(
            [
                "fetch-and-prepare-uci",
                "--dataset-id",
                "42",
                "--snapshot-dir",
                str(tmp_path),
                "--output-path",
                str(tmp_path / "prepared.parquet"),
            ]
        )
