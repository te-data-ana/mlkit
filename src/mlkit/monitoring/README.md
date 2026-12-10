# Model and service monitoring

[MLkit](../../../README.md) | [Pipelines](../../../pipeline/README.md) |
[Serving](../serving/README.md) | [Tracking](../tracking/README.md)

`NannyML` based monitoring compares a labeled `reference` with scored
batch data or API prediction logs (`analysis`), for model versions present in
both cohorts. Prefer a held-out or out-of-time reference rather than in-sample
predictions. A registered model version is required. Depending on available
inputs and task type, **reports include**:

- Prediction outcome summaries (counts, averages and rates).
- When labels are available,
  - realized precision, recall, ROC AUC and observed class rates for classification
  - and realized MAE, RMSE and R² for regression tasks.
- When labels are not available for the `analysis` cohort, `NannyML`
  - Confidence-based performance estimates for classification
  - and direct loss estimates of MAE and RMSE for regression.
- Feature drift alert counts (for non-overlapping `reference` and `analysis`).
- API request counts, error rates and latency percentiles (only applicable for
API `analysis` cohorts).

These are analytical reports, not a configured alerting or production
monitoring service.

## Run monitoring

Based on CSV `reference` and `analysis` predictions for a uce case:

```bash
DATA_DIR=$PWD/data/<use_case> \
uv run mlkit monitor \
  --use_case <use_case> \
  --reference_csv data/<use_case>/reference_predictions.csv \
  --analysis_csv data/<use_case>/analysis_predictions.csv
```

Supply paths to actual scored CSVs; the names above are examples and are not
produced by the default `DVC` pipeline.

Alternatively, `--api` uses configured prediction and error logs. For
partitioned datasets, provide `--reference_dataset` and `--analysis_dataset`
relative to `DATA_DIR`, `--source_reference` and `--source_analysis` as
`batch` or `api`, and optionally `--error_dataset`.
Run `uv run mlkit monitor --help` for all selectors.

**Classification** datasets must contain `predicted_value`, a
`predicted_probability_<class>` column for every class, and `model_version`;
reference labels must cover all classes.

**Regression** datasets instead require a finite `predicted_value`,
`model_version` and complete reference labels.

Feature columns are needed for drift and estimated performance. API error
inputs are optional.
Reports default to `DATA_DIR/monitoring`; `--output_dir` overrides it.

For regression direct-loss estimation, monitoring temporarily disables pandas'
process-wide automatic string inference to support NannyML's categorical
preprocessing. Avoid concurrent work that depends on that pandas option.

Inputs with event times are grouped by calendar month. Undated reference data
is divided into six reproducibly shuffled chunks per model version; undated
analysis forms one chunk. Partially missing timestamps are rejected. Each
summary identifies period, model version and chunk.

## Repeatable monitoring and log ingestion

Separate `DVC` pipelines for use case monitoring select configured cohorts and
log the report to `MLflow`. Run the corresponding training pipeline first:

```bash
uv run dvc repro pipeline/<use_case>/monitoring/dvc.yaml
```

For API logs, ingestion writes month-partitioned Parquet datasets:

```bash
DATA_DIR=$PWD/data/<use_case> \
uv run mlkit ingest-prediction-logs \
  --use_case <use_case>
```

```bash
DATA_DIR=$PWD/data/<use_case> \
uv run mlkit ingest-error-logs \
  --use_case <use_case>
```

By default these read JSONL logs from the configured `LOGGING_DIR` and write
to `DATA_DIR/api_predictions` and `DATA_DIR/api_errors`. Re-ingestion replaces
partitions for months represented in the logs. Set `LOGGING_DIR` to match the
producer; pipeline examples use `data/<use_case>/api_logs`.

The included use case pipelines demonstrate monitoring using simulated API
traffic or batch scoring. Simulation timestamps are not evidence of real
production drift. Protect logs and enable feature logging only when
appropriate for the data.
