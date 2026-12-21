# Weekly traffic forecasting

This example forecasts 168 hourly I-94 westbound traffic volumes as
non-negative real-valued expected counts. It uses hourly and weekday features,
target lags and rolling means, weekly differencing, standardization, temperature
and cloud cover. A weekly seasonal-naive forecast provides a baseline.

The source contains observations of weather, not historical weather forecasts.
Rolling validation and the held-out prediction use observed weather as a
**perfect-weather proxy**. Their metrics do not measure operational forecast
skill. Actual forecasts require independently supplied future weather values,
available at the forecast origin, for every series and hour in the horizon.

Preparation checks duplicated hourly traffic counts agree, averages numerical
weather per hour, and causally fills gaps of at most 168 hours; longer outages
split the series. Missing traffic uses the previous week's value where
available, otherwise the latest previously observed value. Missing weather and
non-positive Kelvin temperatures use the latest previously valid value. The
audit and observation flags record these changes. The pipeline supplies the
flags, so evaluation and tuning reject windows containing imputed targets.
Without flags, training cannot distinguish observed from imputed values.

The default training cutoff is 2018-09-23 23:00, with three prior weekly
validation windows and the following week reserved for the prediction example.
The future weather file contains only `station`, `date_time`, `temp` (Kelvin)
and `clouds_all` (percent), not traffic targets. Timestamps are timezone-naive:
UCI describes local CST but does not establish a DST policy.

```bash
uv sync --extra datasets
uv run dvc repro pipeline/traffic/dvc.yaml
```

See the [forecasting guide](../../docs/forecasting.md) for shared behavior.
Source: Hogue (2019), *Metro Interstate Traffic Volume*, UCI Machine Learning
Repository, [doi:10.24432/C5X60B](https://doi.org/10.24432/C5X60B),
CC BY 4.0.
