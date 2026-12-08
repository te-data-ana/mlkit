# Concrete data

The concrete pipeline create the following local data:

- `raw/uci/`: feature and target snapshots (including variable metadata)
- `prepared.parquet`: validated features
- `splits/`: random training, validation, test and monitoring cohorts
- `manifests/` and `predictions/`: training manifests and batch predictions on held-out test cohort
- `batch_predictions/` and `monitoring/`: scored monitoring cohorts and reports

Generated outputs are not stored in Git.
