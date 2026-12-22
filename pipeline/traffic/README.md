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
weather during forecasting. Preparation preserves missing hours and values without filling them,
including missing values in duplicate-hour records; source temperatures are
retained as supplied. The audit summarizes the prepared snapshot. Training
rejects missing values and timestamp gaps in the selected history.

The default training period is 2018-06-02 03:00 through 2018-07-30 23:00,
with three prior weekly validation windows and the following week reserved
for the prediction example. The prediction history starts on 2018-07-01.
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
