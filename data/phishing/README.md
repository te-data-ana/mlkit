# Phishing data

The phising pipelines create the following local, generated data:

- `raw/uci/`: UCI feature and target snapshots, metadata and variable details
- `prepared.parquet`: validated features and binary target
- `splits/`: stratified training, validation, test and monitoring cohorts
- `manifests/` and `predictions/`: training manifests and batch predictions
- `api_logs/`, `api_predictions/`, `api_errors/` and `monitoring/`: simulated
  serving logs and monitoring datasets and reports

These outputs are not stored in Git. Models are for workflow demonstration,
not production phishing detection.
