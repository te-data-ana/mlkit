import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from dvc.repo import Repo

pytestmark = pytest.mark.usecase


@pytest.mark.dvc
@pytest.mark.integration
@pytest.mark.parametrize("use_case", ["b_demand", "energy", "power_cons", "traffic"])
def test_forecast_pipeline_uses_named_manifest(use_case: str) -> None:
    root = Path(__file__).resolve().parents[2]
    params = yaml.safe_load(
        (root / "pipeline" / use_case / "params.yaml").read_text(encoding="utf-8")
    )
    name = f"{use_case}-{params['model']['model_alias']}-forecast.json"
    manifest = f"data/{use_case}/manifests/{name}"
    with Repo(str(root)) as repo:
        stages = {stage.addressing: stage for stage in repo.index.stages}
        train = stages[f"pipeline/{use_case}/dvc.yaml:train"]
        predict = stages[f"pipeline/{use_case}/dvc.yaml:predict"]
        for stage in (train, predict):
            args = shlex.split(stage.cmd)
            assert args[args.index("--manifest") + 1] == manifest
        assert manifest in {str(dep) for dep in predict.deps}


@pytest.mark.dvc
@pytest.mark.integration
@pytest.mark.parametrize(
    ("use_case", "dataset_id", "target"),
    [
        ("news_pop", 332, "shares"),
        ("productivity", 597, "actual_productivity"),
        ("parkinsons", 189, "total_updrs"),
    ],
)
def test_new_regression_pipelines_wire_api_monitoring(
    use_case: str, dataset_id: int, target: str
) -> None:
    root = Path(__file__).resolve().parents[2]
    with Repo(str(root)) as repo:
        stages = {
            stage.addressing: stage
            for stage in repo.index.stages
            if stage.addressing.startswith(f"pipeline/{use_case}/")
        }
        assert set(stages) == {
            f"pipeline/{use_case}/dvc.yaml:fetch_and_prepare_uci",
            f"pipeline/{use_case}/dvc.yaml:create_split",
            f"pipeline/{use_case}/dvc.yaml:train_model",
            f"pipeline/{use_case}/dvc.yaml:batch_predict",
            f"pipeline/{use_case}/monitoring/dvc.yaml:serve_samples",
            f"pipeline/{use_case}/monitoring/dvc.yaml:ingest_prediction_logs",
            f"pipeline/{use_case}/monitoring/dvc.yaml:ingest_error_logs",
            f"pipeline/{use_case}/monitoring/dvc.yaml:monitor",
        }
        fetch = shlex.split(
            stages[f"pipeline/{use_case}/dvc.yaml:fetch_and_prepare_uci"].cmd
        )
        serve = shlex.split(
            stages[f"pipeline/{use_case}/monitoring/dvc.yaml:serve_samples"].cmd
        )
        monitor = shlex.split(
            stages[f"pipeline/{use_case}/monitoring/dvc.yaml:monitor"].cmd
        )
        assert fetch[fetch.index("--dataset-id") + 1] == str(dataset_id)
        assert serve[serve.index("--sample_size") + 1] == "100"
        dropped = serve[serve.index("--drop_columns") + 1 :]
        assert target in dropped
        if use_case == "parkinsons":
            assert "subject_id" in dropped
        assert monitor[monitor.index("--source_analysis") + 1] == "api"
        assert monitor[monitor.index("--analysis_dataset") + 1] == "api_predictions"
        assert all(
            str(out).startswith(f"data/{use_case}/")
            for stage in stages.values()
            for out in stage.outs
        )


@pytest.mark.dvc
@pytest.mark.integration
def test_dvc_stages_track_and_configure_seed_parameters() -> None:
    root = Path(__file__).resolve().parents[2]
    expected = {
        "pipeline/churn/dvc.yaml:add_reference_dates": ("preparation",),
        "pipeline/churn/dvc.yaml:add_inference_reference_dates": ("preparation",),
        "pipeline/churn/dvc.yaml:train_model": ("training", "model"),
        "pipeline/churn/monitoring/dvc.yaml:serve_samples": ("monitoring",),
        "pipeline/phishing/dvc.yaml:create_split": ("split",),
        "pipeline/phishing/dvc.yaml:train_model": ("training", "model"),
        "pipeline/phishing/monitoring/dvc.yaml:serve_samples": ("monitoring",),
        "pipeline/diabetes/dvc.yaml:create_split": ("split",),
        "pipeline/diabetes/dvc.yaml:train_model": ("training", "model"),
    }
    with Repo(str(root)) as repo:
        stages = {stage.addressing: stage for stage in repo.index.stages}
        for address, components in expected.items():
            stage = stages[address]
            use_case = address.split("/")[1]
            params_path = f"pipeline/{use_case}/params.yaml"
            values = yaml.safe_load((root / params_path).read_text())
            params_dep = next(dep for dep in stage.deps if str(dep) == params_path)
            args = shlex.split(stage.cmd)
            is_training = address.endswith(":train_model")
            if is_training:
                assert args[args.index("--config") + 1] == params_path
            else:
                assert args[args.index("--random_state") + 1] == str(
                    values["random_state"]
                )
            assert "random_state" in params_dep.params
            for component in components:
                flag = f"--{component}_random_state"
                if not is_training:
                    assert args[args.index(flag) + 1] == str(values["seeds"][component])
                assert f"seeds.{component}" in params_dep.params


@pytest.mark.dvc
@pytest.mark.integration
def test_diabetes_pipeline_targets_and_outputs() -> None:
    root = Path(__file__).resolve().parents[2]
    with Repo(str(root)) as repo:
        stages = {
            stage.addressing: stage
            for stage in repo.index.stages
            if stage.addressing.startswith("pipeline/diabetes/")
        }
        assert set(stages) == {
            "pipeline/diabetes/dvc.yaml:fetch_and_prepare_uci",
            "pipeline/diabetes/dvc.yaml:create_split",
            "pipeline/diabetes/dvc.yaml:train_model",
            "pipeline/diabetes/dvc.yaml:batch_predict",
            "pipeline/diabetes/monitoring/dvc.yaml:batch_predict",
            "pipeline/diabetes/monitoring/dvc.yaml:monitor",
        }
        fetch = shlex.split(
            stages["pipeline/diabetes/dvc.yaml:fetch_and_prepare_uci"].cmd
        )
        assert fetch[fetch.index("--dataset-id") + 1] == "891"
        assert "--map-target" not in fetch
        batch = shlex.split(
            stages["pipeline/diabetes/monitoring/dvc.yaml:batch_predict"].cmd
        )
        monitor = shlex.split(
            stages["pipeline/diabetes/monitoring/dvc.yaml:monitor"].cmd
        )
        assert "--add_prediction_timestamp" in batch
        assert (
            monitor[monitor.index("--analysis_dataset") + 1]
            == batch[batch.index("--output_dataset") + 1]
        )
        assert monitor[monitor.index("--source_analysis") + 1] == "batch"
        for stage in stages.values():
            assert all(str(out).startswith("data/diabetes/") for out in stage.outs)


@pytest.mark.dvc
@pytest.mark.integration
def test_all_pipelines_track_training_config_sections() -> None:
    root = Path(__file__).resolve().parents[2]
    with Repo(str(root)) as repo:
        stages = {stage.addressing: stage for stage in repo.index.stages}
        for use_case in (
            "churn",
            "diabetes",
            "iot_network",
            "mushroom",
            "phishing",
            "students",
        ):
            path = f"pipeline/{use_case}/params.yaml"
            train = stages[f"pipeline/{use_case}/dvc.yaml:train_model"]
            monitor = stages[f"pipeline/{use_case}/monitoring/dvc.yaml:monitor"]
            dependency = next(dep for dep in train.deps if str(dep) == path)
            assert {
                "use_case",
                "split.name",
                "random_state",
                "seeds.training",
                "seeds.model",
                "model",
                "preprocessing",
                "training",
                "tuning",
                "calibration",
                "registration",
                "promotion",
            } <= set(dependency.params)
            monitor_dependency = next(dep for dep in monitor.deps if str(dep) == path)
            assert "monitoring" in monitor_dependency.params
            assert "tuning" not in monitor_dependency.params
            assert all("src/config" not in str(dep) for dep in train.deps)


@pytest.mark.dvc
@pytest.mark.integration
def test_dvc_parameter_changes_invalidate_only_consuming_stages(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    source = root / "pipeline/churn/params.yaml"
    params_file = tmp_path / "pipeline/churn/params.yaml"
    params_file.parent.mkdir(parents=True)
    original = yaml.safe_load(source.read_text())
    params_file.write_text(yaml.safe_dump(original))
    main = yaml.safe_load((root / "pipeline/churn/dvc.yaml").read_text())
    monitoring = yaml.safe_load(
        (root / "pipeline/churn/monitoring/dvc.yaml").read_text()
    )
    stages = {}
    for name, stage in (
        ("train_model", main["stages"]["train_model"]),
        ("monitor", monitoring["stages"]["monitor"]),
    ):
        command = (
            f"{shlex.quote(sys.executable)} -c \"open('{name}.out','w').write('ok')\""
        )
        stages[name] = {
            "cmd": command,
            "params": stage["params"],
            "outs": [f"{name}.out"],
        }
    (tmp_path / "dvc.yaml").write_text(yaml.safe_dump({"stages": stages}))

    def dvc(*args: str) -> str:
        return subprocess.run(
            ["dvc", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout

    dvc("init", "--no-scm", "-q")
    dvc("repro")
    changed = yaml.safe_load(source.read_text())
    changed["tuning"]["n_trials"] += 1
    params_file.write_text(yaml.safe_dump(changed))
    status = dvc("status")
    assert "train_model" in status
    assert "monitor:" not in status
    changed = yaml.safe_load(source.read_text())
    changed["monitoring"]["sample_date"] = "2026-08-01"
    params_file.write_text(yaml.safe_dump(changed))
    status = dvc("status")
    assert "monitor" in status
    assert "train_model:" not in status
