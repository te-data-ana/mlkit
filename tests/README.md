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

For a focused test, pass its path to `uv run pytest`. The default pytest
configuration discovers core and use-case tests and reports coverage for
`src/mlkit`. To run only the core tests without the bundled package:

```bash
uv run --isolated --no-group use-cases pytest tests
```

The `use-cases` group remains enabled with `--no-dev`; exclude it explicitly
when it is not needed. Tests use temporary data and isolated MLflow state.
Install hooks with `uv run pre-commit install` and run them with
`uv run pre-commit run --all-files`. CI runs locked installation, Ruff,
format checks and tests with at least 90% core statement coverage; see
[CI](../.github/workflows/ci.yaml).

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
