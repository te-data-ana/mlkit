# Forecasting

[MLkit](../README.md) | [Use cases](../use_cases/README.md) |
[Training](../src/mlkit/training/README.md) |
[Tracking](../src/mlkit/tracking/README.md)

Forecasting predicts future values of one or more regularly sampled series
from their observed target histories. It is separate from row-based
classification and regression: it uses MLForecast with a regression
estimator, a historical input contract and a dedicated batch workflow.
The [power consumption example](../pipeline/power_cons/README.md) supplies a
complete dataset-specific pipeline.

## Define a forecasting use case

Create a `ForecastingUseCase` from `mlkit.use_cases` with a name, description,
series, timestamp and target columns, a forecast horizon, an explicit minimum
history and MLForecast parameters. For example:

```python
from mlkit.use_cases import ForecastingUseCase
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import LocalStandardScaler

DEMAND = ForecastingUseCase(
    name="demand",
    description="Hourly demand",
    series_column="series",
    time_column="time",
    target_column="demand",
    horizon=24,
    min_history=24,
    mlforecast_params={
        "freq": "h",
        "lags": [1, 24],
        "date_features": ["hour", "dayofweek"],
        "lag_transforms": {1: [RollingMean(window_size=6)]},
        "target_transforms": [LocalStandardScaler()],
    },
)
```

`mlforecast_params` accepts `freq`, `lags`, `date_features`, `lag_transforms`
and `target_transforms`. `freq` must be a positive fixed pandas frequency and
is also used to validate the input grid. The other options may be omitted or
set to `None`, subject to MLForecast's feature requirements. The estimator
and feature-computation thread count are supplied by MLkit. Transform objects
are copied for model construction and prediction.

Set `min_history` to the *required number of observations per series* for
prediction. It must cover every raw lag and lag-transform key, but rolling
windows and target transforms can require more; the use-case author must
account for their combined requirements. Training also needs at least one
usable training row, a horizon of baseline history and all evaluation
windows. MLForecast fits target transforms on the supplied prediction history.

Register the instance in the separate `mlkit.forecasting_use_cases` entry-point
group, or call `register_forecasting_use_case()` in the current process:

```toml
[project.entry-points."mlkit.forecasting_use_cases"]
demand = "my_package.demand:DEMAND"
```

- Training and prediction require the input history to be a long-format DataFrame
with **exactly** the configured series, time and target columns. IDs must be
nonempty strings, values finite, timestamps timezone-naive, and each series
strictly increasing on a regular grid without duplicates or gaps.
- Training requires all series to share the same timestamp grid.
- Prediction requires exactly the fitted series and a common final timestamp.
- Forecasts contain the series and timestamp columns plus `prediction`.

## Training and batch prediction

Prepare a Parquet file satisfying the contract. The included `forecast-prepare`
command is tailored to the UCI power-consumption snapshot; other datasets might
need their own preparation. Create a strict YAML configuration:

```yaml
use_case: demand
model_alias: linreg
model_params: {}
random_state: 42
n_jobs: 1
register_model: false
```

Select an estimator that supports regression in the
[model catalog](../src/mlkit/models/README.md#model-catalog). Run:

```bash
uv run mlkit forecast-train \
  --config forecast.yaml \
  --data history.parquet \
  --manifest forecast.json
```

```bash
uv run mlkit forecast-predict \
  --use-case demand \
  --data history.parquet \
  --manifest forecast.json \
  --output predictions.parquet
```

Training uses three rolling validation windows and one final held-out window,
each the length of the configured horizon. Each origin fits only earlier
observations; a previous-horizon seasonal-naive forecast provides a baseline.
MAE and RMSE are recorded for the model and baseline, both in aggregate and
per window and series. The saved model is fitted through the final test origin,
not refitted on held-out targets. The batch job truncates its input history to
that manifest cutoff, even if later observations are present.

## Tracking and manifests

MLflow stores the pyfunc forecast, prediction contract, configuration, rolling
metrics and evaluation predictions. It also records prepared-data provenance
and an optional preparation audit. The forecast manifest selects the exact
logged model by run, URI and ID. Its `training` Python attribute is a
`ManifestForecast` snapshot, serialized under the `prediction` JSON key:
it records the forecasting task, series/time/target columns, frequency,
horizon, minimum history, fitted series IDs and cutoff.

Loading checks this snapshot against both the logged model and the selected
use case. Changes to any of these use case fields are rejected even if the
use case name is unchanged; description changes are allowed. Frequency
spelling must match exactly. Feature and transform configuration is retained
in the selected fitted model, not compared against the current use case in
the manifest.

The model name is `{use_case}-forecast-model` even without registration; the
version is null unless registered. A registered forecast model has a positive
integer version. Manifest publication occurs only after the run succeeds.
Preserve both the MLflow tracking database and artifact store for loading.
Load only trusted model artifacts: MLflow models use Python serialization.

Forecast training does not automatically provide tabular tuning, promotion,
HTTP serving or monitoring. Those workflows use different contracts.
Forecast input does not include future covariates, and timezone or daylight
saving interpretation must be established by the data owner before use.

## Code organization

The corresponding code is organized as follows:
- use case contracts: `mlkit.use_cases.forecasting`
- use case discovery: `mlkit.use_cases.registry`
- use case configuration: `mlkit.config.schemas`
- model construction: `mlkit.models.factory`
- rolling evaluation and its shared history-based prediction primitive: `mlkit.training.forecasting`
- forecast-specific MLflow logging: `mlkit.tracking.forecasting`
- model loading: `mlkit.serving.model_loader`
- typed manifest contracts: `mlkit.tracking.manifest`
- separate job entry points:
    - `mlkit.train.train_forecasting_job`
    - `mlkit.batch_predict.predict_forecasting_job`
