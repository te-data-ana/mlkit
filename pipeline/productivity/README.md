# Garment productivity pipeline

[All pipelines](../README.md) | [Data layout](../../data/productivity/README.md)

This observational example predicts recorded team productivity. Overtime,
incentives, idle time, and other features may only be known during or after
production, so the results do not demonstrate pre-shift forecasting.

```bash
uv run dvc repro pipeline/productivity/dvc.yaml
uv run dvc repro pipeline/productivity/monitoring/dvc.yaml
```

The data is split chronologically, keeping each date together; resulting row
fractions are approximate. Tuning uses expanding temporal folds. Missing
work-in-progress values are imputed from the fit data. Although the UCI
description says productivity ranges from 0 to 1, some source targets exceed
1; they are retained and predictions are not clipped.

Monitoring samples 100 records from the monitoring cohort and replays their
historical event dates through the API with feature logging enabled. This
simulated traffic is not evidence of production drift.

UCI Machine Learning Repository (2020),
[Productivity Prediction of Garment Employees](https://doi.org/10.24432/C51S6D),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
