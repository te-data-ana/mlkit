# Bicycle rental count pipeline

[MLkit](../../README.md) | [All pipelines](../README.md) |
[Use case](../../use_cases/src/use_cases/bikerent) |
[Parameters](params.yaml) | [Data layout](../../data/bikerent/README.md)

This demonstration predicts the count of bicycles rented in an hour using
calendar information and normalized weather observations. The latter may not be
available in advance, so historical evaluation does not establish prospective
forecast performance.

```bash
uv run dvc repro pipeline/bikerent/dvc.yaml
uv run dvc repro pipeline/bikerent/monitoring/dvc.yaml
```

The first pipeline downloads and snapshots UCI data, validates it, and creates
50/10/20/20 chronological cohorts. Dates stay together, so realized fractions
are approximate. Training uses temporal cross-validation, tunes and registers a
random forest, and scores the held-out test cohort. The `log1p` target
transform permits zero counts; predictions and metrics are on the original
count scale and are not clipped.

Monitoring samples 1000 records from the later monitoring cohort and sends them
through the API, using their historical dates as replay event times. It ingests
the API logs and compares them with test predictions available in `predictions/`.
This is simulated traffic, not evidence of production drift. The pipeline enables
feature logging and requires model registration.

Fanaee-T, H. (2013), [Bike Sharing](https://doi.org/10.24432/C5W894),
UCI Machine Learning Repository, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
