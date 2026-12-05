# Churn data

The churn pipelines create the following local, generated data:

- `raw/`: Raw churn input CSV files and .dvc pointers.
- `partitioned`: validated data stored in year/month partitoned Parquet files
- `splits/`: temporally split training, validation, test and monitoring cohorts
- `manifests/` and `predictions/`: training manifests and batch predictions
- `api_logs/`, `api_predictions/`, `api_errors/` and `monitoring/`: simulated
  serving logs and monitoring datasets and reports

These outputs are not stored in Git. Models are for workflow demonstration,
not production churn prediction.
