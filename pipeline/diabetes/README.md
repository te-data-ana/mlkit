# Diabetes pipeline

[MLkit](../../README.md) | [All pipelines](../README.md) |
[Use-case implementation](../../use_cases/src/use_cases/diabetes) |
[Parameters](params.yaml) | [Data layout](../../data/diabetes/README.md)

This binary workflow uses UCI dataset 891, CDC Diabetes Health Indicators.
The target `diabetes_binary` is `0` for no diabetes and `1` for prediabetes
or diabetes. Inputs include health and demographic indicators; the source
identifier is metadata, not a model feature.

This is a workflow demonstration, **not a clinical diagnostic tool**. Protect
the health and demographic data and evaluate suitability and fairness before
any other use.

## Reproduce

Install the workspace as described in the [quick start](../../README.md#quick-start).
The pipeline fetches the UCI data over the network using the optional
`datasets` extra. Training can require substantial CPU, time and storage:

```bash
uv run dvc repro pipeline/diabetes/dvc.yaml
uv run dvc repro pipeline/diabetes/monitoring/dvc.yaml
```

The pipeline snapshots and validates data, makes stratified cohorts, trains,
registers and scores a test cohort. The [preset](params.yaml) enables tuning,
feature selection and `isotonic` calibration. Monitoring requires the
registered model and batch-scores the independent monitoring cohort against
undated test predictions. Its added timestamp is prediction time, not source
collection time. Drift analysis treats raw integer category codes as numeric,
unlike model preprocessing. See the [data layout](../../data/diabetes/README.md)
and [shared reproducibility guidance](../README.md#data-and-reproducibility).

## Dataset attribution

*CDC Diabetes Health Indicators* (2017),
[UCI Machine Learning Repository](https://doi.org/10.24432/C53919). UCI
directs users to the
[original dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
for licensing and acknowledgment terms; review those terms before use.
