# Weekly steel-industry energy forecasting

This example forecasts 672 consecutive 15-minute electricity consumption
observations (kWh) for one steel industry. UCI 851 labels `Usage_kWh` as a
feature and `date` as Other; preparation explicitly selects them as target and
timestamp. The UCI `Load_Type` target and all other source features are
excluded. The series identifier is not a model feature.

The target is nonnegative, forecasts are inverse-transformed and clipped at
zero. The model uses lags 1, 4, 96, 192 and 672, a variety of rolling means,
a seasonal mean, hour and day-of-week calendar features, and daily and weekly
Fourier terms with three harmonics each. It differences the target at 672 steps
and then applies `LocalStandardScaler`; lag features operate on the transformed
target. Prediction requires at least 2689 observations. Fourier and calendar
features are derived from timestamps; no external future covariates are required.

The source contains 35040 observations at 15-minute intervals. Source rows are
not chronologically ordered; preparation audits their order, sorts them, and
rejects duplicate or off-grid timestamps. It does not impute gaps. The selected
training and prediction histories must be complete and regular. Timestamps
remain timezone-naive because the source does not establish a timezone or
data-availability policy.

Training ends at 2018-12-24 23:45. Twelve nonoverlapping weekly rolling
validation windows, 18 days apart from June through December, are compared
with a weekly seasonal-naive baseline. The one-year source does not permit
full-year validation while retaining the earlier tuning and training history.
The final model is fitted on all selected training history. Batch prediction uses
observations through that same cutoff and forecasts 2018-12-25 00:00 through
2018-12-31 23:45, without using the held-out targets as input. Metrics and
predictions are examples, not evidence of operational performance. A future
snapshot may differ and require different window settings.

```bash
uv sync --extra datasets
uv run dvc repro pipeline/energy/dvc.yaml
```

The pipeline writes the raw snapshot, month-partitioned prepared data and
audit, metrics, named MLflow manifest, and predictions under `data/energy/`.
Both MLflow tracking metadata and artifacts are needed to load the model;
load only trusted serialized models in a compatible environment. The preset uses
four earlier tuning windows and 128 trials. See the
[forecasting guide](../../docs/forecasting.md) for shared behavior.

Source: V E, Sathishkumar, Shin, Changsun, and Cho, Yongyun (2021),
*Steel Industry Energy Consumption*, UCI Machine Learning Repository,
[doi:10.24432/C52G8C](https://doi.org/10.24432/C52G8C), CC BY 4.0.
