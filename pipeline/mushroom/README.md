# Mushroom pipeline

[MLkit](../../README.md) | [All pipelines](../README.md) |
[Use-case implementation](../../use_cases/src/use_cases/mushroom) |
[Parameters](params.yaml) | [Data layout](../../data/mushroom/README.md)

This binary workflow uses UCI Secondary Mushroom dataset 848. The target maps
poisonous or unknown edibility to `0` and edible to `1`. Inputs comprise
measurements and categorical characteristics; nullable categories remain
null in prepared data and requests and are represented separately in the
model.

The dataset describes simulated mushrooms. **Do not use this model to decide
whether a mushroom is safe to eat.**

## Reproduce

Install the workspace as described in the [quick start](../../README.md#quick-start).
UCI access needs a network connection; training can require substantial
compute and storage:

```bash
uv run dvc repro pipeline/mushroom/dvc.yaml
uv run dvc repro pipeline/mushroom/monitoring/dvc.yaml
```

The pipeline snapshots data, makes stratified cohorts, trains and registers a
model, and scores the test cohort. The [preset](params.yaml) enables tuning,
feature selection and `isotonic` calibration. Monitoring requires registration
and serves 1,000 monitoring records with a simulated timestamp, then ingests
API logs and compares them with test predictions. See the
[data layout](../../data/mushroom/README.md) and
[snapshot reproducibility notes](../README.md#data-and-reproducibility).

## Dataset attribution

Wagner, D., Heider, D. and Hattab, G. (2021), *Secondary Mushroom*,
[UCI Machine Learning Repository](https://doi.org/10.24432/C5FP5Q),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
