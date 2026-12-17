---
name: Project Tooling and Dependency Standards
description: "Use when changing project dependencies, pyproject.toml, uv.lock, pre-commit configuration, tests, notebooks, or repository tooling. Covers uv workflows, lockfile management, validation, and project conventions."
applyTo: ["pyproject.toml", "**/pyproject.toml", "uv.lock", ".pre-commit-config.yaml", "**/*.py", "**/*.ipynb", "**/*.md"]
---
# Project Tooling and Dependency Standards

## uv and dependencies

- Use `uv` for environment, dependency, and command management.
- Run project commands with `uv run` so they use the locked project environment.
- Add dependencies to the appropriate workspace member with `uv add --package <member> <dependency>`; use `--dev` for development dependencies.
- Update dependencies through the relevant `pyproject.toml` and regenerate the shared root `uv.lock` with `uv lock`; do not edit `uv.lock` manually.
- Keep both packages' declared Python requirements (`>=3.12,<3.13`) and the lockfile consistent after dependency changes.
- Do not commit virtual environments, generated caches, coverage output, or local experiment artifacts unless the repository explicitly requires them.

## Project configuration

- The root `pyproject.toml` configures the `mlkit` package and workspace tooling; `use_cases/pyproject.toml` configures the `mlkit-use-cases` workspace member, which depends on `mlkit`.
- Preserve the reusable `src/mlkit/` and domain-specific `use_cases/src/use_cases/` package layouts, and the separate `tests/` and `use_cases/tests/` test suites.
- Keep dependency and tooling changes focused; avoid unrelated formatting or configuration churn.

## Compatibility and artifacts

- Backward compatibility is not required.
- Do not add versions to model manifest formats or schemas. MLflow model registry versions may still be recorded in manifests.
- Do not add documentation about staleness or retraining requirements for existing models or artifacts.

## Validation and hooks

- Run `uv run pytest` for the full test suite; it discovers both test directories. Use focused pytest targets while iterating, then run the full suite before completing a change.
- To run core tests without the bundled use-case package, use `uv run --isolated --no-group use-cases pytest tests`.
- Run `uv run pre-commit run --all-files` when changing Python, configuration, documentation, or notebook files.
- Respect pre-commit autofixes from Ruff, formatting, whitespace, notebook stripping, and secret detection; review the resulting diff before finishing.
- Do not bypass secret detection or commit credentials, tokens, personal data, or other sensitive values.

## Notebooks

- Keep notebooks reproducible and minimize committed cell output.
- Run the configured notebook cleanup hook before committing notebook changes.
