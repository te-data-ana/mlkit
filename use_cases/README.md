# Use-case contracts

[MLkit](../README.md) | [Pipelines](../pipeline/README.md) |
[Data preparation](../src/mlkit/data/README.md)

The `mlkit-use-cases` workspace package contains domain-specific schemas and
feature builders. The reusable `mlkit` package owns the
[`UseCase` contract](../src/mlkit/use_cases/base.py) and
[entry-point registry](../src/mlkit/use_cases/registry.py). The workspace
registers bundled use cases in [pyproject.toml](pyproject.toml); external packages
can expose the same `mlkit.use_cases` entry-point group.

Forecasting uses the separate `ForecastingUseCase` contract and
`mlkit.forecasting_use_cases` entry-point group. See the
[forecasting guide](../docs/forecasting.md) for its input contract and workflow.

## Tabular contracts for classification and regression tasks

Every use case has a `name` and `description` and declares the type of `task`
("classification" or "regression"). Further, it defines
* `target_column`,
* `feature_schema` and a feature builder,
* `categorical_columns`,
* `split_strategy`,
* optional `time_column`, `index_column`, `group_column` and `metadata_fields`.

Temporal use cases require a `time_column`; for others, events use `timestamp`.

Group-random use cases declare a group column as metadata; splitting and
cross-validation keep its values disjoint without using it as a feature.

`target_values` is a `ClassTargetValues` ordered class set for classification
(default `(0, 1)`) or a `ContinuousTargetValues` Pydantic annotation for
regression. Regression annotations must accept numerical values and reject
nonfinite values. Observed targets obey these constraints; finite model
predictions are not constrained to the observed target domain by the contract.
An explicitly configured target transformation can constrain predictions,
as in the [wine quality case](../pipeline/winequal/README.md).

Feature schemas validate `DataFrames` at workflow boundaries and API requests.
Additional target, time and metadata columns are validated when present; unknown
`DataFrame` columns are filtered.

Binary contracts use classes `(0, 1)` and validation-based threshold
selection; multiclass contracts use the largest class probability. Shared
training, batch prediction, API, and monitoring workflows consume the
contract. Regression predictions are continuous values without probabilities,
classification thresholds or probability calibration. See the
[case guides](../pipeline/README.md#use-cases) for datasets and examples.

## Add a use case

1. Define a `Pydantic` feature schema and, if needed, a `scikit-learn`-compatible
   feature builder/transformer. Use `IdentityFeatureBuilder` when no
   domain-specific feature engineering is required.
2. Construct a `UseCase` with the correct task and target values, metadata, split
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
