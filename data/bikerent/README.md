# Bicycle rental data

The bikerent pipelines produce the following local data:

- `raw/uci/`: UCI feature, target, ID, and metadata snapshots
- `prepared.parquet`: validated features, date, and target
- `splits/`: date-grouped temporal training, validation, test, and monitoring cohorts
- `manifests/` and `predictions/`: model manifests and held-out test predictions
- `api_logs/`, `api_predictions/`, `api_errors/`, and `sample_predictions/`:
  simulated API traffic and ingested logs
- `monitoring/`: monitoring reports

Generated outputs are not stored in Git.
