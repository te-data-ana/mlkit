# Concrete compressive strength pipeline

[MLkit](../../README.md) | [All pipelines](../README.md) |
[Use case](../../use_cases/src/use_cases/concrete) |
[Parameters](params.yaml) | [Data layout](../../data/concrete/README.md)

This demonstration predicts compressive strength in MPa from seven mixture
component amounts in kg/m³ and concrete age in days. It is not a validated
engineering design or safety tool.

```bash
uv run dvc repro pipeline/concrete/dvc.yaml
uv run dvc repro pipeline/concrete/monitoring/dvc.yaml
```

The first pipeline fetches UCI data over the network, removes exact duplicate
source rows and creates seeded random cohorts. Different measurements of the
same mixture can still occur across cohorts and CV folds, making evaluation
optimistic. Training tunes a random forest, registers a model and scores the
test cohort. Monitoring compares test predictions with independently scored
monitoring data; prediction timestamps are simulated, not collection times or
evidence of production drift. Promotion is opt-in and compares MAE in MPa.

The preset uses `log` for the strictly positive strength target. Predictions and
metrics are converted back to MPa.
See [target transformations](../../src/mlkit/training/README.md#regression-target-transformations).

UCI labels blast furnace slag as integer, but the supplied data contains
fractional measurements, so the schema treats it as continuous.

Yeh, I. (1998), [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67),
UCI Machine Learning Repository, licensed CC BY 4.0.
