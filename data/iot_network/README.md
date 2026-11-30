# IoT network data

The IoT network pipelines create local, generated data:

- `raw/uci/`: UCI feature, target and ID snapshots, metadata and variable details
- `prepared.parquet`: validated features and the multiclass target
- `splits/`: stratified fit, validation, test and monitoring cohorts
- `manifests/` and `predictions/`: training manifests and batch predictions
- `api_logs/`, `api_predictions/`, `api_errors/` and `monitoring/`: simulated
  serving logs and monitoring datasets and reports

These outputs are not stored in Git. Models are for workflow demonstration,
not production intrusion detection.
