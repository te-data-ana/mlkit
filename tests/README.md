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
configuration discovers both suites and reports coverage for `src/mlkit`.
To run only the core tests without the bundled package:

```bash
uv run --isolated --no-group use-cases pytest tests
```

The `use-cases` group remains enabled with `--no-dev`; exclude it explicitly
when it is not needed. Install hooks with `uv run pre-commit install` and run
them with `uv run pre-commit run --all-files`.

## Test markers

Each test must have at least one isolation marker. `unit` tests focus on a
component with external dependencies isolated; temporary local files are
fine. `integration` tests exercise multiple production components or real
service/tool boundaries. Markers can be inherited from a module or class.

The other markers describe independent aspects and may overlap with either
isolation marker:

- `smoke`: a fast, representative critical-path check.
- `dvc`: DVC pipeline behavior.
- `usecase`: a bundled use-case contract or workflow.

All tests in `use_cases/tests` should have the `usecase` marker, including
integration tests. Pytest rejects unregistered markers and reports tests
missing an isolation marker during collection, before `-m` deselection.
Select tests without producing partial coverage reports, for example:

```bash
uv run pytest --no-cov -m unit
uv run pytest --no-cov -m smoke
uv run pytest --no-cov -m "usecase and integration"
uv run pytest --no-cov -m "dvc and integration"
```

Keep fixtures near their consumers, sharing only genuinely common setup.
Prefer deterministic data, function-scoped temporary paths and isolated
MLflow/DVC state. Core tests should not depend on bundled use cases or their
pipeline files.

## Coverage

CI runs locked installation, Ruff, format checks and tests with at least 90%
core statement coverage; see
[CI](../.github/workflows/ci.yaml).

The 90% gate is **core statement coverage**; bundled use-case code and
branch coverage are not gated. To inspect branch coverage for both packages
and report each scope separately:

```bash
uv run pytest -o "addopts=--import-mode=prepend --strict-markers" \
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
