# Garment productivity data

The pipeline creates local, untracked data:

- `raw/uci/`: source features, targets, metadata and variable descriptions
- `prepared.parquet` and `splits/`: validated data and chronological cohorts
- `manifests/` and `predictions/`: model manifests and held-out test predictions
- `api_logs/`, `api_predictions/`, `api_errors/`, `sample_predictions/` and
`monitoring/`: simulated API traffic, ingested logs and monitoring reports

Generated data is not committed.
