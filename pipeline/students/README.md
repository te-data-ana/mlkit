# Student outcomes pipeline

[MLkit](../../README.md) | [All pipelines](../README.md) |
[Use-case implementation](../../use_cases/src/use_cases/students) |
[Parameters](params.yaml) | [Data layout](../../data/students/README.md)

This workflow uses UCI dataset 697 to classify outcomes at the end of the
normal course duration: dropout (`0`), enrolled (`1`), or graduate (`2`).
Inputs include first- and second-semester results, so this is not an
enrollment-time prediction. The dataset is imbalanced, particularly for the
enrolled class.

The dataset includes demographic information from one institution. This
demonstration **must not be used for automated decisions about students**;
protect the data and assess fairness and suitability.

## Reproduce

Install the workspace as described in the [quick start](../../README.md#quick-start).
The pipeline fetches UCI data over the network; training may require
substantial compute and storage:

```bash
uv run dvc repro pipeline/students/dvc.yaml
uv run dvc repro pipeline/students/monitoring/dvc.yaml
```

The pipeline snapshots and validates data, makes stratified cohorts, trains
and registers a model, and scores the test cohort. The [preset](params.yaml)
enables tuning, feature selection and `isotonic` calibration. Monitoring
requires registration and serves 400 independent monitoring records with a
simulated timestamp, then ingests logs and compares against test
predictions. The pipeline explicitly enables feature logging; do not use it
unchanged with sensitive data when that logging is inappropriate.

Multiclass predictions expose a probability for each class. See
[evaluation](../../src/mlkit/evaluation/README.md) for macro metrics,
the [data layout](../../data/students/README.md), and
[snapshot reproducibility](../README.md#data-and-reproducibility).

## Dataset attribution

Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021),
*Predict Students' Dropout and Academic Success*,
[UCI Machine Learning Repository](https://doi.org/10.24432/C5MC89),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
