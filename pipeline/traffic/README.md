# Weekly traffic forecasting

This example forecasts 168 hourly I-94 westbound traffic volumes as
non-negative real-valued expected counts. It uses hourly and weekday features,
target lags and rolling means, weekly differencing, standardization, temperature
and cloud cover. It also generates daily and weekly Fourier terms with three
harmonics each (periods 24 and 168 hours). A weekly seasonal-naive forecast
provides a baseline.

The source contains observations of weather, not historical weather forecasts.
Rolling validation and the held-out prediction use observed weather as a
**perfect-weather proxy**. Their metrics do not measure operational forecast
skill. Actual forecasts require independently supplied future weather values,
available at the forecast origin, for every series and hour in the horizon.

Preparation checks duplicated hourly traffic counts agree and averages numerical
weather per hour. The traffic feature schema validates finite temperature and
cloud cover between 0 and 100 before averaging, and validates history and future
weather during forecasting. Preparation forward-fills whole target gaps of up
to 12 hours and carries the preceding weather values onto inserted rows. Longer
gaps and unrelated missing weather values remain unresolved; source temperatures
are retained as supplied. The audit summarizes imputation and the prepared
snapshot. Training rejects missing values and timestamp gaps in the selected history.

The default training period is 2015-10-27 08:00 through 2018-07-30 23:00,
with 12 weekly validation windows 32 days apart, from August 2017 through
July 2018. Tuning uses four earlier windows and 128 trials; the following week
is reserved for the prediction example. The prediction history starts on
2016-08-01.
Snapshot-level imputation uses eventual gap lengths and may cause validation
to score imputed targets; metrics can be biased. A refreshed UCI snapshot may
have different gaps and require a different training window.
The separate `oracle` stage generates the future weather file from prepared
observations. The file contains only `station`, `date_time`, `temp` (Kelvin)
and `clouds_all` (percent), not traffic targets. Timestamps are timezone-naive:
UCI describes local CST but does not establish a DST policy.
The stage uses the shared evaluation-only oracle CLI with `--use-case traffic`,
as described in the
[forecasting guide](../../docs/forecasting.md#training-and-batch-prediction).

```bash
uv sync --extra datasets
uv run dvc repro pipeline/traffic/dvc.yaml
```

See the [forecasting guide](../../docs/forecasting.md) for shared behavior.
Source: Hogue (2019), *Metro Interstate Traffic Volume*, UCI Machine Learning
Repository, [doi:10.24432/C5X60B](https://doi.org/10.24432/C5X60B),
CC BY 4.0.
