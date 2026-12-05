# Phishing URL pipeline

[MLkit](../../README.md) | [All pipelines](../README.md) |
[Use-case implementation](../../use_cases/src/use_cases/phishing) |
[Parameters](params.yaml) | [Data layout](../../data/phishing/README.md)

This binary workflow uses UCI PhiUSIIL dataset 967. Its 50 model inputs are
precomputed numeric URL and webpage features; raw URL, domain, TLD and page
title are not model inputs. The pipeline inverts source labels so that `1`
means phishing and `0` legitimate. Some features are derived probabilities or
similarity scores and may contain information from dataset construction.

## Reproduce

Install the workspace as described in the [quick start](../../README.md#quick-start).
The pipeline fetches the dataset via the optional `datasets` extra; network
access, disk space and potentially substantial CPU time are required:

```bash
uv run dvc repro pipeline/phishing/dvc.yaml
uv run dvc repro pipeline/phishing/monitoring/dvc.yaml
```

The first pipeline snapshots and prepares UCI data, creates stratified
`fit`/`validation`/`test`/`monitoring` cohorts, trains and registers a model,
and scores test data. The [preset](params.yaml) enables tuning, feature selection
and `isotonic` calibration. Monitoring requires a registered model and at least
1,000 monitoring rows: it serves a sample without replacement, ingests API
logs and compares them with test predictions.

Test predictions are an undated reference and are divided into reproducibly
shuffled baseline chunks. API timestamps are simulated, so drift results
demonstrate the workflow rather than real temporal drift. Outputs include
`data/phishing/raw/uci`, `prepared.parquet`, `splits`, `manifests`,
`predictions`, API logs and monitoring reports, plus MLflow state.

See [snapshot reproducibility](../README.md#data-and-reproducibility) and
the [UCI preparation command](../../src/mlkit/data/README.md#acquire-a-uci-snapshot).

## Dataset attribution

Prasad, A. and Chandra, S. (2024), *PhiUSIIL Phishing URL (Website)*,
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
[associated paper](https://doi.org/10.1016/j.cose.2023.103545).
