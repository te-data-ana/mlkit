# Parkinson's telemonitoring data

The pipeline creates local, untracked data:

- `raw/uci/`: source features, targets, metadata and variable descriptions
- `prepared.parquet` and `splits/`: validated data and subject-disjoint cohorts
- `manifests/` and `predictions/`: model manifests and held-out test predictions
- `api_logs/`, `api_predictions/`, `api_errors/`, `sample_predictions/` and
`monitoring/`: simulated API traffic, ingested logs and monitoring reports

These are health-related research data. Secure generated data and logs;
feature logging is enabled by the monitoring example. Subject identifiers
are used only for cohort assignment and are omitted from API requests.
Generated data is not committed.
