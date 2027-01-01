# Development and quality

[MLkit](../README.md) | [Use cases](../use_cases/README.md) |
[Pipelines](../pipeline/README.md)

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The default workspace
environment includes development tools and the bundled use-case package:

```bash
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

For a focused test, pass its path to `uv run pytest`. Core tests in `tests/`
use synthetic use cases and configuration; bundled contract, configuration,
and DVC pipeline tests live in `use_cases/tests/`. The default pytest
configuration discovers both suites. Core [unit tests](unit/) mirror the
packages in [`src/mlkit/`](../src/mlkit/) where practical, so tests for
`mlkit.data` are under [`unit/data/`](unit/data/), for example.
[`unit/cli/`](unit/cli/) groups the single CLI module's tests by command;
cross-package import checks and [`unit/tooling/`](unit/tooling/) are other
intentional exceptions.
[Bundled unit tests](../use_cases/tests/unit/) are under the use-case test
root. Run either directory directly, or select `-m unit` to include both. Core
[integration tests](integration/) group data preparation and storage,
training and tuning, tracking, serving, monitoring, forecasting, and tooling
by boundary.
[Bundled integration tests](../use_cases/tests/integration/) stay under the
use-case test root. Select both with `-m integration`. To run only the core
tests without the bundled package:

```bash
uv run --isolated --no-group use-cases pytest tests
```

The workspace-level pytest configuration disables MLflow telemetry during test
runs. MLflow otherwise starts a background telemetry consumer that is not part
of the test contract.

The root [`conftest.py`](../conftest.py) forces Matplotlib's non-interactive
`Agg` backend. On a desktop session (including WSLg), Matplotlib otherwise
selects Tk, and a Tk figure garbage-collected on another thread  aborts the
whole run with `Fatal Python error: Illegal instruction`
(`Tcl_AsyncDelete: async handler deleted by the wrong thread`).
Code that only saves or logs plots should create `matplotlib.figure.Figure`
objects rather than use `pyplot`.

The `use-cases` group remains enabled with `--no-dev`; exclude it explicitly
when it is not needed. Install hooks with `uv run pre-commit install` and run
them with `uv run pre-commit run --all-files`.

## Test file names

Name unit modules `test_unit_<subject>.py` and integration modules
`test_int_<subject>.py` in both test roots. End-to-end modules use
`test_<subject>.py`. Keep basenames unique across both roots: pytest's
configured `prepend` import mode can otherwise produce import-file mismatches.
When subjects collide within a level, add a short component or behavior
qualifier. Name unit files for the primary source module or entry point they
exercise, such as `test_unit_forecast_training.py` for
`mlkit.forecasting.training`. Closely related cases can share a file, and a
large module can use multiple behavior-specific files; do not split solely
to match every source file. Move fixtures with their consumers, retaining
shared fixtures at the nearest common test directory.

## Test function names

Prefer `test_<subject>_<expected_behavior>[_<condition>]`, for example
`test_read_jsonl_log_flattens_features`. Describe the observable behavior
and add a condition when useful; keep names concise and accurate for every
parameterized case. Treat this as guidance rather than a rigid template and
retain existing names that are already clear.

## Test markers

Each test must have exactly one testing level. Tests under `tests/unit`,
`tests/integration`, and `tests/e2e` receive their respective level
automatically, including tests in subdirectories. The `use_cases/tests/unit`
and `use_cases/tests/integration` directories similarly apply their respective
level and the `usecase` marker.

- `unit`: focused tests of a component with external dependencies isolated.
- `integration`: tests spanning real components or service/tool boundaries.
- `e2e`: representative complete workflows from input through output.

The other markers describe execution characteristics and may be combined with
any level:

- `smoke`: a fast, representative critical-path check.
- `dvc`: DVC pipeline behavior.
- `usecase`: a bundled use-case contract or workflow.
- `slow`: a test with a measured high runtime.
- `external`: a test that requires a live service or network access. Local
  SQLite, subprocesses, and in-process API clients are not external.

Add execution-characteristic markers explicitly where applicable. Tests
outside the directories above must declare a level on the test or inherit one
from a module or class. Pytest rejects unregistered markers and reports tests
with missing or conflicting levels before `-m` deselection.

```bash
uv run pytest tests/unit
uv run pytest use_cases/tests/unit
uv run pytest -m "unit and not slow and not external"
uv run pytest -m "integration and not external"
uv run pytest -m "e2e and not external"
uv run pytest -m "not external"
```

The [end-to-end tests](e2e/) use small synthetic datasets and temporary
MLflow storage. They cover classification through manifest- and registry-backed
serving and batch prediction, regression through batch scoring of a logged
model, and forecasting from prepared and newer history through complete
horizons. Run them with
`uv run pytest tests/e2e` without downloading datasets or starting a server.
Use `--durations=12` to inspect the longest test phases in a run.
Fresh-process single-worker reproducibility checks cover seeded tabular and
forecast tuning and predictions; they do not guarantee deterministic results
for parallel training or across dependency and platform versions.

Keep fixtures near their consumers, sharing only genuinely common setup.
Prefer deterministic data, function-scoped temporary paths and isolated
MLflow/DVC state. Core tests should not depend on bundled use cases or their
pipeline files.

Shared data builders in [`support/`](support/) return fresh frames. Use
`sample_config_yaml` for a temporary YAML config without starting tracking.
Monitoring fixtures shared by unit and integration tests live in
[`integration_cases`](support/integration_cases/).
Request `local_mlflow_uri` only for tests that use real tracking or registry
state; it provides temporary SQLite and restores MLflow's process settings
and environment when the test ends. The `registered_model` fixture also
trains and promotes a model, so reserve it for registry-backed integration
tests. API tests use real prediction logs in a temporary directory, and
in-process CLI dispatch tests keep pytest's logging handlers intact.

## Coverage

Coverage is opt-in for local runs. CI runs locked installation, Ruff, format
checks and the full offline suite with at least 90% core statement coverage; see
[CI](../.github/workflows/ci.yaml).

To run the same coverage gate locally:

```bash
uv run pytest -m "not external" --cov=src/mlkit \
  --cov-report=term-missing --cov-fail-under=90
```

The 90% gate is **core statement coverage**; bundled use-case code and
branch coverage are not gated. To inspect branch coverage for both packages
and report each scope separately:

```bash
uv run pytest -m "not external" \
  --cov=src/mlkit --cov=use_cases/src/use_cases --cov-branch --cov-report=term
uv run coverage report --include="src/mlkit/*"
uv run coverage report --include="use_cases/src/use_cases/*"
```

These reports include branch opportunities, so their totals are not directly
comparable to the core statement-only CI gate.

## License compliance

The project is [MIT licensed](../LICENSE). Generate and check the dependency
license report with:

```bash
uv sync --all-groups
uv run pip-licenses --format=json --output-file=license-report.json
uv run python scripts/check_licenses.py license-report.json
```

The [policy](../license-policy.json) reports GPL packages but rejects AGPL,
SSPL, and proprietary labels without an exact documented exception; missing
or unrecognized labels require review. CI uploads the report. Pull requests
also run GitHub Dependency Review using
[its configuration](../.github/dependency-review-config.yml); the repository
dependency graph must be enabled for that action.
