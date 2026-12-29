# Power consumption day-ahead forecasting

For the reusable contract, configuration and tracking workflow, see the
[forecasting guide](../../docs/forecasting.md).

This example forecasts power consumption in three distribution zones for the
next 1008 ten-minute steps. It uses a single recursive MLForecast model backed
by an estimator from the regression catalog. The MLForecast configuration uses:

- Target lags 1, 6, 144, 288 and 1008 (ten minutes, one hour, one day,
  two days and one week).
- Hour and day of week calendar features.
- Daily and weekly Fourier features with three harmonics each, generated from
  timestamps using periods of 144 and 1008 ten-minute observations.
- At lag 1, rolling means over 6, 144 and 1008 steps and a seasonal rolling
  mean over 6 daily samples.
- At lag 144, rolling means over 6 and 144 steps; at lag 288, a rolling mean
  over 144 steps.

The target is differenced at 1008 steps, then standardized per series using
`LocalStandardScaler`. All lag features are calculated on the transformed
target. Prediction requires at least 2016 observations per series: 1008 for
weekly differencing and another 1008 for the longest lag or rolling window.
Transforms are fitted on the supplied history at prediction time.
The feature and transform choices and the minimum history are defined in
[`params.yaml`](params.yaml); the sampling frequency and horizon belong to
the registered use case.

Zone IDs identify series but are not model features. Temperature and wind speed
are dynamic features shared across the three zones; the source does not specify
their units. Other weather and diffuse-flow measurements are excluded.

The source contains observed weather, not historical weather forecasts. Rolling
validation and the held-out prediction use observed temperature and wind speed
as a **perfect-weather proxy**; their metrics do not measure operational forecast
skill. Real forecasts require independently supplied future values available at
the forecast origin for every zone and ten-minute step.

```bash
uv sync --extra datasets
uv run dvc repro pipeline/power_cons/dvc.yaml
```

Change the parameters or use DVC overrides to run experiments. For example:

```bash
uv run dvc exp run pipeline/power_cons/dvc.yaml --name shorter-windows \
  -S 'pipeline/power_cons/params.yaml:forecast.features.lag_transforms.RollingMean.0.grid.window_size=[6,72]'
uv run dvc exp show
```

`RollingMean.0` identifies the first transform group. DVC tracks the training
parameters and aggregate metrics; MLflow records the full configuration,
expanded features and detailed evaluation for comparing runs.
`seeds.training` and `seeds.model` inherit the root `random_state` by default;
set either independently to vary tuning and SHAP sampling or estimator
randomness.
Estimator tuning is enabled under `tuning` in `params.yaml`, using four earlier
rolling windows and 128 trials. It freezes the selected parameters before the
validation windows. See the
[forecasting guide](../../docs/forecasting.md#optional-hyperparameter-tuning)
for the additional history requirements and parameter precedence.

The pipeline uses `dataset_id` from its parameters and the registered
preparation specification to fetch the UCI snapshot, records a timestamp audit
and reshapes the targets into `(zone, date_time, power, temperature, wind_speed)`
stored in month-partitioned Parquet (`data/power_cons/prepared`).
`training.start`/`training.end` and `prediction.start`/`prediction.end` select
the time ranges read for training and batch prediction;
the prediction range must cover at least 2016 observations
per zone and end on or after the fitted cutoff. Preparation rejects duplicate
and off-grid timestamps but preserves gaps and missing values; selected training
and prediction windows must be complete and regular.

The default training and prediction history ends at 2017-12-29 23:50; the
following day is reserved for the prediction example. The separate `oracle`
stage extracts observed future weather into a Parquet file with `zone`,
`date_time`, `temperature` and `wind_speed`, without power targets. Each zone has
144 future rows. Twelve daily validation windows, spaced 19 days apart from
June through December, use a previous-day seasonal-naive baseline and observed
future weather. The one-year source does not permit full-year validation while
retaining the earlier tuning and training history. The logged model is fitted
on all training data after validation. MLflow records the configuration,
contract, aggregate metrics, per-window/per-zone metrics and predictions. The
prediction file contains `(zone, date_time, prediction)`.

The separate forecast manifest identifies the exact MLflow model and, when
`registration.enabled: true`, its registry version. The batch command may use
newer observed history on the fitted frequency grid without retraining the
estimator.
Both MLflow tracking metadata and artifacts are needed to load the model. The
model is serialized with Python object serialization; load only trusted
artifacts and use a compatible MLkit environment.

The source does not identify its timestamp timezone. Values are retained as
timezone-naive, not interpreted as UTC or Morocco local time. Deployment requires
a verified timezone and an explicit DST and data-availability policy.

Source: Salam, A. and El Hibaoui, A. (2018), *Power Consumption of Tetouan
City*, UCI Machine Learning Repository,
[doi:10.24432/C5B034](https://doi.org/10.24432/C5B034), CC BY 4.0.
