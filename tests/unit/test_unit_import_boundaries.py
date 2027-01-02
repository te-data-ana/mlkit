"""Test package import boundaries."""

import subprocess
import sys

import pytest


def test_job_imports_keep_forecast_training_out_of_tabular_and_batch_jobs() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import mlkit.serving.batch\n"
                "import mlkit.training.jobs\n"
                "assert 'mlkit.forecasting.jobs.batch' not in sys.modules\n"
                "assert 'mlkit.forecasting.model_loader' not in sys.modules\n"
                "import mlkit.forecasting.jobs.batch\n"
                "assert 'mlkit.forecasting.jobs.training' not in sys.modules\n"
                "assert 'mlkit.forecasting.tracking' not in sys.modules\n"
            ),
        ],
        check=True,
    )


def test_forecast_training_import_does_not_load_tabular_workflow() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import mlkit.forecasting.training\n"
                "assert 'mlkit.training' not in sys.modules\n"
                "assert 'mlkit.evaluation' not in sys.modules\n"
            ),
        ],
        check=True,
    )


def test_task_metrics_are_usable_without_loading_tabular_workflows() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import mlkit.classification.metrics\n"
                "import mlkit.regression.metrics\n"
                "assert 'mlkit.training' not in sys.modules\n"
                "assert 'mlkit.serving' not in sys.modules\n"
            ),
        ],
        check=True,
    )


@pytest.mark.usefixtures("isolated_cli_environment", "synthetic_use_case_registry")
@pytest.mark.smoke
def test_project_package_import_does_not_load_cli() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import mlkit; assert 'mlkit.cli' not in sys.modules",
        ],
        check=True,
    )
