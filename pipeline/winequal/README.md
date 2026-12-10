# Wine quality regression pipeline

[All pipelines](../README.md) | [Parameters](params.yaml) |
[Data layout](../../data/winequal/README.md)

This demonstration predicts integer quality scores from 0 to 10 from
physicochemical measurements and red or white wine color. It is not a
validated assessment of wine quality.

```bash
uv run dvc repro pipeline/winequal/dvc.yaml
uv run dvc repro pipeline/winequal/monitoring/dvc.yaml
```

The UCI feed currently contains 1,599 red and 4,898 white samples, although
its metadata reports 4,898 instances. The pipeline explicitly includes
`color` (labeled `Other` by UCI) and removes exact source-row duplicates.
Seeded random splits can still place similar wines in multiple cohorts.
Quality scores are imbalanced.

Training scales quality to [0, 1], clips the endpoints to 0.000001 and
0.999999, and applies logit. Predictions are inverse-transformed and rounded
to the nearest integer, with ties to even, between 0 and 10. Predictions
remain numeric floats in the regression API. This rounding affects tuning,
evaluation, batch and API predictions, not just presentation. The
transformation round-trips valid integer scores but is not invertible for
arbitrary continuous values.

Monitoring samples 400 held-out wines without replacement and sends simulated
API requests with the target removed. It compares ingested API logs against
test batch predictions; simulated traffic is not evidence of production drift
and does not include ground truth.

Cortez, P., Cerdeira, A., Almeida, F., Matos, T. and Reis, J. (2009),
[Wine Quality](https://doi.org/10.24432/C56S3T), UCI Machine Learning
Repository, licensed CC BY 4.0.
