# Data preparation

[MLkit](../../../README.md) | [Pipelines](../../../pipeline/README.md) |
[Use cases](../../../use_cases/README.md)

MLkit **validates** input against a `UseCase` contract, **prepares** Parquet datasets,
and **creates** `fit`, `validation`, `test`, and `monitoring` cohorts. The contract, not
the experiment YAML, defines the *features*, *target*, *time column,* and *split
strategy*. `Pydantic` coercion applies; unknown `DataFrame` columns are filtered.
Direct calls to lower-level training and prediction functions expect validated
input.

## Acquire a UCI snapshot

The bundled UCI pipelines fetch a snapshot and prepare it with the optional
`datasets` extra. For example, phishing maps the source labels so that `1`
means phishing:

```bash
uv run --extra datasets mlkit fetch-and-prepare-uci \
  --dataset-id 967 \
  --snapshot-dir data/phishing/raw/uci \
  --output-path data/phishing/prepared.parquet \
  --use_case phishing \
  --map-target label 0 1 --map-target label 1 0
```

The command saves *feature* and *target* snapshots, *metadata*, *variable details*,
and *identifiers* when available. To include a source column whose UCI role is
`Other` as a feature, pass `--include-other COLUMN` (repeat for multiple columns).
Requested names must match UCI metadata and the original table.

Column names are automatically normalized to `snake_case`, without a use case all
columns are retained, including multiple or non-binary targets. With a use case,
`fetch-and-prepare-uci` validates and filters for that contract.

`--map-target` takes a normalized target name and JSON scalar source and
result values; repeat it for each mapping. Quote JSON strings in the shell,
for example `--map-target species '"setosa"' 0`.

For multi-target data, `--select-target` explicitly selects one normalized
target without changing the raw snapshot. `--rename-column SOURCE DESTINATION`
renames normalized columns, and `--date-column COLUMN FORMAT` parses dates
with an explicit format; both options can be repeated.

`--deduplicate` removes duplicate source identifier, feature and target rows
from the prepared output, not the snapshot. Comparison ignores the DataFrame
index and happens before target mapping and use case filtering; the first
occurrence is retained. A fresh fetch does not necessarily reproduce an older
snapshot; see [DVC reproducibility](../../../pipeline/README.md#data-and-reproducibility).

For UCI forecasting, `forecast-prepare` uses `--dataset-id`, `--use-case`,
`--snapshot-dir`, and `--dataset-name` (a month-partitioned dataset under
`DATA_DIR`). A registered specification supplies the timestamp format, source
columns and stable series IDs. It audits the time grid and can explicitly
select targets from either the target or feature table, combine a date and
integer hour, select target-table covariates, and map fixed categorical values
to numeric indicators. Unknown categories are rejected and missing categories
remain missing. See the
[forecasting guide](../../../docs/forecasting.md).

## Prepare CSV data

For temporal use cases, `prepare-data` validates a CSV under `DATA_DIR/raw`
and writes month-partitioned Parquet data under `DATA_DIR/partitioned`:

```bash
DATA_DIR=$PWD/data/churn \
uv run mlkit prepare-data \
  --use_case churn --input_csv training.csv
```

The [churn workflow](../../../pipeline/churn/README.md) first generates
synthetic dates for its inputs. Optional CSV `--deduplicate` compares all
loaded source columns after validation, including columns later filtered out;
duplicates are retained by default.

## Create cohorts

Temporal splits use a partitioned dataset and order cohorts `fit`,
`validation`, `test`, and `monitoring`. Equal timestamps remain together, so
actual fractions can differ from requested fractions. Date bounds are
inclusive and must be supplied together or omitted together.

```bash
DATA_DIR=$PWD/data/churn \
uv run mlkit create-split \
  --use_case churn \
  --dataset_name partitioned \
  --start_date 2025-01-01 \
  --end_date 2026-06-30 \
  --validation_fraction 0.1 \
  --test_fraction 0.1 \
  --monitoring_fraction 0.1 \
  --split_name temporal-70-10-10-10
```

Annother option is to use `--input_parquet` relative to `DATA_DIR` instead.
For (stratified) random use cases fractions refer to the full input, `fit`
receives the remainder, `monitoring` may be zero. Setting `--random_state`
is optional.

For group-random use cases the fractions apply to unique groups, not rows.
Groups are disjoint between cohorts and actual row fractions are recorded in
the metadata. Group identifiers are metadata and are not model features.

```bash
DATA_DIR=$PWD/data/<use_case> \
uv run mlkit create-split \
  --use_case <use_case> \
  --input_parquet prepared.parquet \
  --validation_fraction 0.1 \
  --test_fraction 0.2 \
  --monitoring_fraction 0.0 \
  --split_name <split_name>
```

This writes split Parquet files
* `<split_name>_fit.parquet`,
* `<split_name>_validation.parquet`,
* `<split_name>_test.parquet`,
* `<split_name>_monitoring.parquet` (might be empty)

and JSON metadata `<split_name>.json` under `data/<use_case>/splits`.
Training checks this metadata. See `uv run mlkit create-split --help` and
the relevant [pipeline parameters](../../../pipeline/README.md) for details.

## Related workflows

- [Training and cohort usage](../training/README.md)
- [Batch predictions and runtime paths](../serving/README.md)
- [Monitoring datasets and log ingestion](../monitoring/README.md)
