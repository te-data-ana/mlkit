# Use-case contracts

[MLkit](../README.md) | [Pipelines](../pipeline/README.md) |
[Data preparation](../src/mlkit/data/README.md)

The `mlkit-use-cases` workspace package contains domain-specific schemas and
feature builders. The reusable `mlkit` package owns the
[`UseCase` contract](../src/mlkit/use_cases/base.py) and
[entry-point registry](../src/mlkit/use_cases/registry.py). The workspace
registers six use cases in [pyproject.toml](pyproject.toml); external packages
can expose the same `mlkit.use_cases` entry-point group.

Every use case has a `name` and `description` and declares its `feature_schema`,
`target_column`, optional `time_column` and `index_column`, `metadata_fields`,
`target_classes`, `split_strategy`, `categorical_columns` and a feature builder.
Temporal use cases require a time column; for others, events use `timestamp`.

Feature schemas validate `DataFrames` at workflow boundaries and API requests.
Additional target, time and metadata columns are validated when present; unknown
`DataFrame` columns are filtered.

Binary contracts use classes `(0, 1)` and validation-based threshold
selection; multiclass contracts use the largest class probability. Shared
training, batch prediction, API, and monitoring workflows consume the
contract. See the [case guides](../pipeline/README.md#use-cases) for datasets
and examples.

## Add a use case

1. Define a `Pydantic` feature schema and, if needed, a `scikit-learn`-compatible
   feature builder/transformer. Use `IdentityFeatureBuilder` when no
   domain-specific feature engineering is required.
2. Construct a `UseCase` with the correct target classes, metadata, split
   strategy, and time semantics. Add validation and feature tests.
3. Expose the instance as an entry point in the `mlkit.use_cases` group.
   `get_use_case()` discovers installed entry points; `register_use_case()`
   also supports in-process registration.
4. Add a parameter file and `DVC` pipelines under `pipeline/<name>/`; select
   the registered name for preparation, training, scoring, serving and
   monitoring. Configure appropriate data access, licensing and safety
   caveats.
5. Test the end-to-end contract and retrain models when feature logic or input
   data changes.

Experiment YAML is not a substitute for input validation. See
[training](../src/mlkit/training/README.md) and
[development](../tests/README.md) for workflow and test details.
