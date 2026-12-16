# Power consumption day-ahead forecasting

For the reusable contract, configuration and tracking workflow, see the
[forecasting guide](../../docs/forecasting.md).

This example forecasts power consumption in three distribution zones for the
next 144 ten-minute steps. It uses a single recursive MLForecast model backed
by an estimator from the regression catalog. Features are
- target lags 1, 144 and 1008 and
- the hour, minute and day of week;
- a six-step rolling mean at lag 1.

The target is standardized per series using `LocalStandardScaler`. Prediction
requires at least 1008 observations per series, and scaling uses the supplied
history.

Zone IDs identify series but are not model features. Weather, wind and diffuse
flows are observed at the time and are not assumed available in the future; they
are excluded.

```bash
uv sync --extra datasets
uv run dvc repro pipeline/power_cons/dvc.yaml
```

The pipeline fetches the UCI snapshot, records a timestamp audit and reshapes
the targets into `(zone, date_time, power)`. It validates each series and
rejects duplicates, gaps and irregular timestamps.

The last day is a held-out test; the preceding three days are separate rolling
validation windows. Every prediction uses only observations available at its
origin, with a previous-day seasonal-naive baseline. The logged model was fitted
immediately before the test day; it is not silently refitted on test data. MLflow
records the configuration, contract, aggregate metrics, per-window/per-zone metrics
and predictions. The prediction file contains `(zone, date_time, prediction)`.

The separate forecast manifest identifies the exact MLflow model and, when
`register_model: true`, its registry version. The batch command uses history
through the manifest cutoff and never feeds the test day's actuals to the model.
Both MLflow tracking metadata and artifacts are needed to load the model. The
model is serialized with Python object serialization; load only trusted
artifacts and use a compatible MLkit environment.

The source does not identify its timestamp timezone. Values are retained as
timezone-naive, not interpreted as UTC or Morocco local time. Deployment requires
a verified timezone and an explicit DST and data-availability policy.

Source: Salam, A. and El Hibaoui, A. (2018), *Power Consumption of Tetouan
City*, UCI Machine Learning Repository,
[doi:10.24432/C5B034](https://doi.org/10.24432/C5B034), CC BY 4.0.
