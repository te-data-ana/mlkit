# Wine quality data

The pipeline creates local, untracked data:

- `raw/uci/`: source features, targets, metadata and variable descriptions
- `prepared.parquet` and `splits/`: validated, deduplicated data and random cohorts
- `manifests/` and `predictions/`: model manifests and held-out test predictions
- `api_logs/`, `api_predictions/`, `api_errors/` and `monitoring/`: simulated
  API traffic, ingested logs and monitoring reports
