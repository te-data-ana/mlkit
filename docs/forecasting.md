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
series, timestamp and target columns, sampling frequency and forecast horizon:

```python
from mlkit.use_cases import ForecastingUseCase

DEMAND = ForecastingUseCase(
    name="demand",
    description="Hourly demand",
    series_column="series",
    time_column="time",
    target_column="demand",
    frequency="h",
    horizon=24,
)
```

Frequency must be a positive fixed pandas frequency and is used to validate
the input grid.

For numeric dynamic covariates, define a Pydantic schema with required `int`
or `float` fields and assign its class to `dynamic_features`:

```python
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Weather(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    temperature: float
    cloud_cover: Annotated[float, Field(ge=0, le=100)]


# Configure the use case with dynamic_features=Weather.
```

Schema field names, in declaration order, are the feature columns. They must
be distinct from the series, time and target columns and cannot use aliases or
defaults. History and future inputs are checked against the same schema and
must contain finite numeric values. Preparation can preserve missing source
values while checking present values; model-level before validators then see
the missing values and must handle them, and their errors are not ignored.
After-model validators run when the complete record validates.

For optional, internally generated Fourier seasonality, configure specifications
under `forecast.features`:

```yaml
forecast:
  features:
    fourier:
      - season_length: 24
        k: 3
      - season_length: 168
        k: 3
```

Season lengths are numbers of observations, and `k` is the number of sine and
cosine harmonics. Both must be positive integers, with `2 * k < season_length`;
equivalent harmonics across periods are rejected. The generated names are
`sin1_<season_length>`, `cos1_<season_length>`, and so on. They must not
collide with input or other forecast-feature names. Fourier settings are part of
the fitted model's feature metadata. Omit `fourier` to disable the feature.

MLkit uses `utilsforecast.feature_engineering.fourier` to generate a period
table and maps each timestamp to a fixed phase: the number of frequency steps
since the timezone-naive Unix epoch, rounded down, modulo the season length.
Thus the same timestamp has the same values across series, history windows,
evaluation origins and prediction cutoffs. The terms are generated for both
history and future timestamps; callers must not supply them as external
covariates. Fourier-only forecasts need no future-covariate file. Weather and
other external features, if configured, remain required.

`target_type` selects the observed target domain and prediction policy:

- `continuous` (default): finite real-valued observations and predictions.
- `nonnegative_continuous`: non-negative real observations; predictions
  clipped at zero.
- `count`: non-negative integer-valued observations; predictions clipped at
  zero and retained as real-valued expected counts.

Clipping happens after inverse target transformations for prediction, rolling
evaluation and tuning. It does not round counts or change recursive model
state.

Register the instance in the separate `mlkit.forecasting_use_cases` entry-point
group, or call `register_forecasting_use_case()` in the current process:

```toml
[project.entry-points."mlkit.forecasting_use_cases"]
demand = "my_package.demand:DEMAND"
```

- Training and prediction require the input history to be a long-format DataFrame
with exactly the configured series, time, target and optional dynamic-feature columns. IDs must be
nonempty strings, values finite, timestamps timezone-naive, and each series
strictly increasing on a regular grid without duplicates or gaps.
- Training requires all series to share the same timestamp grid.
- Prediction requires exactly the fitted series and a common final timestamp.
- Forecasts contain the series and timestamp columns plus `prediction`.
- When dynamic features are configured, prediction also requires a separate
future frame with the series, timestamp and all configured features for every
step and series. The CLI accepts this as `--future-covariates` Parquet; it must
not contain targets. Features must genuinely be available at the origin.

## Training and batch prediction

The `forecast-prepare` command fetches a UCI snapshot and uses a registered
`UCIForecastingPreparation` specification to map normalized source columns and
target columns to stable series IDs. A single target maps to one series; multiple
targets become long-format series with shared timestamp-level features. Specify
the dataset ID and registered use case on the command line. The specification
contains the explicit timestamp format, optional UCI Other-role columns,
dynamic-feature mappings and duplicate policy. Its `target_source` selects
the UCI targets table by default, or the features table explicitly when the
forecast target is a UCI feature, as in the
[energy example](../use_cases/src/use_cases/energy/preparation.py).
An optional `hour_column` adds a validated integer hour (0-23) to a parsed
midnight date. `target_feature_columns` explicitly selects dynamic source
columns from the UCI target table. `categorical_features` maps each source
category to an indicator column or `None` for a reference category. Unknown
categories are rejected, and missing categories remain missing. See the
[bike demand specification](../use_cases/src/use_cases/b_demand/preparation.py)
for all three options.
Register it under
`mlkit.uci_forecasting_preparations` with the same name as the forecasting use
case; see the [power](../use_cases/src/use_cases/power_cons/preparation.py) and
[traffic](../use_cases/src/use_cases/traffic/preparation.py) specifications for
examples. Import the class from `mlkit.forecasting.preparation`.

Preparation validates non-missing values, rejects off-grid timestamps and,
by default, preserves gaps and nulls without imputation. Duplicate timestamps are rejected
unless the specification explicitly requests exact deduplication or aggregation.
Exact deduplication compares selected forecasting columns. Aggregation requires an
explicit rule for each feature and rejects conflicting
targets; a missing input remains missing in that column. The audit records
per-series quality before and after resolution. The `target_gap_summary` for
each series records the forecast `horizon` in frequency steps and separate
`short` and `long` summaries. Each summary has the number of gap windows
(`count`), their total missing steps (`total_steps`), and the longest window
(`max_length`); all are zero for an empty category. Short gaps are no longer
than the horizon; long gaps are longer. The `target_gaps` list contains only
long windows, with inclusive ISO timestamp `start` and `end` and `length` in
frequency steps. Gaps combine absent timestamps and null targets and are limited
to the first and last observed on-grid timestamps; a duplicate timestamp in the
before audit is missing if any of its targets is null. The horizon is a reporting
threshold, not a guarantee that a short gap is suitable for imputation.
The existing `missing_timestamps` and `missing_values` counts remain separate,
with `missing_values` counting null values in rows rather than absent timestamps.

Optionally, pass `--max-target-gap N` to `forecast-prepare` to forward-fill
entire target gaps of at most `N` frequency steps after duplicate resolution.
Absent timestamps and null targets count towards the same gap. Longer gaps are
not partially filled, leading gaps without a preceding value remain missing,
and eligible trailing nulls are filled. Missing timestamps within eligible gaps
are inserted; their dynamic features inherit values from the row immediately
before the gap, including any missing feature values. Existing dynamic features
are unchanged. The audit records the strategy, limit, inserted timestamps and
per-series filled target and feature counts; `removed_rows` still counts only
duplicate removals.

Snapshot-level imputation uses the eventual length of each complete gap, so it
is not strictly point-in-time causal. Rolling evaluation may score imputed
targets as observations, and its metrics can therefore be biased. This
preparation step does not mask imputed values during evaluation.

The optional `preparation.max_target_gap` in a `ForecastConfig` YAML validates
the same positive limit; the preparation CLI takes the explicit flag, so a
pipeline must pass the setting to that command. For a different feature set,
update both the use-case schema and the specification's feature mapping and
aggregation rules. Every configured dynamic feature must also be available for
the whole forecast horizon at prediction time. If all dynamic features are
removed, remove the future-covariate stage and arguments from that pipeline.

The prepared dataset may be incomplete; training and prediction validate the
selected history strictly and reject gaps or missing values. The dataset lives under
`DATA_DIR/<dataset-name>` with `year=/month=` partitions, and the timestamp audit
is written to `DATA_DIR/<dataset-name>.audit.json`; pass `--dataset-name` to
`forecast-prepare`, `forecast-train` and `forecast-predict`.

Optionally restrict the data read to an inclusive time range (a date-only `end`
includes the whole day, and both bounds are required together). Training reads
`training.start` and `training.end` from the YAML configuration; prediction takes
`--start`/`--end` (or `prediction.start`/`prediction.end` when driven by DVC).
Prediction uses the supplied observed history, which must end at or after the
model's fitted cutoff on the same frequency grid and cover the required history.

Create a strict YAML configuration:

```yaml
use_case: demand
random_state: 42

seeds:
  training: inherit
  model: inherit

model:
  model_alias: linreg
  model_params: {}

training:
  n_jobs: 1

registration:
  enabled: false

forecast:
  min_history: 29
  season_length: 24
  num_validation_windows: 3
  step_size: 24
  refit_every: 1
  features:
    lags: [1, 24]
    date_features: [hour, dayofweek]
    lag_transforms:
      RollingMean:
        - lags: [1, 24]
          grid:
            window_size: [3, 6]
    target_transforms:
      - name: LocalStandardScaler
```

For a UCI-backed pipeline, `dataset_id` may also be included for DVC;
forecast training does not require it. Track the preparation specification as
a pipeline dependency.

For a use case with dynamic features, pass `--future-covariates` to
`forecast-train` to supply the future-frame example logged with the model.
The same flag is required for batch prediction. History contains the configured
numeric features; the future Parquet frame contains only the series, time and
those features, with one row per fitted series and forecast time. The logged
pyfunc accepts a single DataFrame combining history rows with future rows whose
target is null. Training requires complete, regularly spaced history with no
missing targets or dynamic features; select a suitable time range in the
training configuration.

For an evaluation-only perfect-information experiment, extract observed future
features from a prepared dataset with the shared oracle:

```bash
uv run python -m mlkit.forecasting.oracle \
  --use-case demand \
  --dataset-name demand/prepared \
  --cutoff '2017-11-30 23:00:00' \
  --future data/demand/future_weather.parquet
```

The cutoff is the exact last historical timestamp, not a date-only inclusive
end bound. The output contains only series, timestamps and dynamic features for
the complete configured horizon. It uses future observations and must not be
treated as an operational weather forecast.

For each lag-transform type, each group expands the Cartesian product of its
`lags` and `grid` values. Use `params` for fixed constructor arguments;
without `grid` a group creates one parameter set. Multiple groups express
non-rectangular combinations. Literal lists in `params` are not expanded.
Target transforms are an ordered list, and each entry accepts `name` and
optional `params`.

The power-consumption [configuration](../pipeline/power_cons/params.yaml)
shows multiple groups and a differencing transform.

Supported lag transforms are `RollingMean`, `RollingStd`, `RollingMin`,
`RollingMax`, `RollingQuantile`, their `SeasonalRolling` and `Expanding`
counterparts, as well as `ExponentiallyWeightedMean`. Supported target
transforms are `Differences`, `LocalStandardScaler`, `LocalMinMaxScaler`,
`LocalRobustScaler`, and `LocalBoxCox`. Unknown names and arguments are
rejected; arbitrary Python imports and custom callables are not supported in
YAML. The estimator and feature-computation thread count are supplied by MLkit.

Set `forecast.min_history` to the required number of observations per series for this
experiment. It must cover every raw lag and lag-transform key. Rolling windows
and target transforms can require more: the author must account for their
combined requirements. Training additionally needs a usable training row,
baseline history and all evaluation windows. MLForecast fits target
transforms on the supplied prediction history.

Select an estimator that supports regression in the
[model catalog](../src/mlkit/models/README.md#model-catalog). Run:

```bash
uv run mlkit forecast-train \
  --config forecast.yaml \
  --dataset-name demand/prepared
```

By default, the manifest is written to
`manifests/{use_case}-{model_alias}-forecast.json` under the configured data
directory (`data/` under the project root by default).
Use `--manifest` to specify a different path, for example when a DVC pipeline
declares its output. The same file is logged to MLflow under `manifest/`.

`random_state` is the root seed. `seeds.training` controls the Optuna sampler
and SHAP sampling; `seeds.model` controls estimators that support
`random_state`. Each defaults to `inherit`, or accepts an integer from 0 to
4294967295. Set model randomness with `seeds.model`, not
`model.model_params.random_state`. The optional `--random_state`,
`--training_random_state`, and `--model_random_state` flags override YAML.
For component flags, `inherit` clears a YAML override and follows the effective
root.

```bash
uv run mlkit forecast-predict \
  --use-case demand \
  --dataset-name demand/prepared \
  --manifest data/manifests/demand-linreg-forecast.json \
  --output predictions.parquet
```

Training uses rolling validation windows, each the length of the configured
horizon. `num_validation_windows` defaults to 3; `step_size` defaults to the
horizon and controls the distance between origins. Smaller steps produce
overlapping forecasts, each counted separately in aggregate metrics. Larger
steps leave gaps. `refit_every` defaults to 1 (refit at every origin); set it
to a positive integer to refit at that interval, or `null` to fit only at the
first origin. Training and prediction at each origin use only earlier
observations. Choose origins and refit cadence to match the intended deployment
and cover representative conditions.

### Visualize validation windows

Before training, inspect the configured windows over a prepared dataset:

```bash
uv run mlkit forecast-plot-windows \
  --config pipeline/energy/params.yaml \
  --dataset-name energy/prepared
```

The command displays the first sorted series in an interactive Matplotlib
window. Select another with `--series`; override the training range with
`--start` and `--end`, or explore alternatives with `--horizon`, `--step-size`
and `--num-validation-windows`. A horizon different from the registered
use-case horizon is hypothetical. The range selects the data used to anchor
the windows, so zoom in the figure rather than changing the range to inspect
a smaller section. The command needs an interactive Matplotlib backend.

The report lists each origin and window, the configured `min_history`, and the
feature-history minimum derived from the configured lags and transforms. It
also shows available history before the first window and the separate training
and, when enabled, tuning guards. A feature minimum is not a guarantee that a
model can be fitted on particular values. For data-dependent or unsupported
transforms, the minimum is reported as unknown with a lower bound. If a
window or the required history does not fit, the command displays any complete
windows and exits unsuccessfully after the plot closes. Invalid grids are
rejected; all series must satisfy the training data contract and share a grid.

### Optional hyperparameter tuning

To tune a regression estimator with a catalog search space, such as `ridge` or
`lgbm`, add:

```yaml
tuning:
  enabled: true
  n_trials: 32
  n_splits: 4
  metric: mae
```

Tuning is disabled by default; `mae` is the only supported forecasting tuning
metric. `n_trials` defaults to 50 and `n_splits` to 4. Each trial uses the
catalog's regression search space and the configured forecast features. Sampled
parameters override `model.model_params` for searched keys; other model
parameters remain fixed. A model without a catalog search space cannot be tuned.
The training seed controls the Optuna sampler and the model seed controls the
trial estimator. `training.n_jobs` is the total CPU job budget. During tuning,
trials use the budget for Optuna-level parallelism; each trial keeps estimator
and feature computation threads at one to avoid nested oversubscription.
Parallel trials may be nondeterministic even with fixed seeds, and results can
also differ across environments.

Tuning uses rolling windows entirely before the first evaluation window, with
the configured horizon and step size. It minimizes unrounded MAE on the
original target scale, averaged across tuning windows. Selected parameters are
frozen during the subsequent rolling evaluation and reused to fit the final
model on all training data. The tuning score is a selection score, not an
evaluation metric. More history is required for the inner windows in addition
to the feature history and outer evaluation windows; insufficient history or an
unsuccessful fit raises an error.

For `lgbm`, forecast tuning uses `LightGBMCV` to select the number of boosting
iterations as well as other hyperparameters. Its forecast-specific controls
default to:

```yaml
model:
  model_alias: lgbm
  model_params:
    n_estimators: 5000
  early_stopping:
    enabled: true
    n_windows: 2
    eval_every: 10
    early_stopping_evals: 2
    early_stopping_pct: 0.01
```

`n_estimators` is a hard cap. Each trial evaluates recursive forecast MAE every
`eval_every` boosting rounds, including a final shorter interval if needed.
After `early_stopping_evals` evaluation intervals, it stops if the percentage
improvement from that earlier evaluation is below `early_stopping_pct`. A zero
MAE stops immediately. The best evaluated iteration and its MAE are used for
trial selection, and the selected tree count is used for outer evaluation and
the final fit. Tuning fits a separate booster for each window, regardless of
`refit_every`; the configured refit cadence still applies to outer evaluation.
The tuning windows select both hyperparameters and iterations; outer validation
remains separate.

When tuning is disabled, early stopping still selects the iteration using the
fixed LightGBM parameters. It evaluates `n_windows` rolling windows (default 2)
from history ending before the first outer validation window; it then uses the
selected count for rolling evaluation and the final fit. This stopping history
must be long enough for the configured feature history, forecast horizon and
windows, or training raises an error. The standalone `n_windows` setting does
not change the tuned path, which continues to use `tuning.n_splits`.

Set `model.early_stopping.enabled` to `false` to use the configured number of
estimators without early stopping and preserve the configured refit cadence.
Non-LightGBM tuning also uses that cadence. These forecast settings are
distinct from the row-based training early-stopping settings. Early stopping is
enabled by default for LightGBM forecasts, including runs without tuning, and
adds runtime for the selection backtest. Conflicting LightGBM iteration,
stopping, thread or seed aliases, callable objectives, class weights and DART
boosting are rejected in the early-stopping path. Stopping settings, the cap,
selected iteration, score and window count are recorded in forecast training
metadata.

During rolling validation, windows remain sequential and the CPU job budget is
used by the estimator when supported and by MLForecast feature computation.
Native thread pools are limited to avoid nested parallelism. The same allocation
is used for the final fit. Set `training.n_jobs` to a positive integer or `-1`
to use all CPUs available to the process.

The required `season_length` is measured in observations independently of the
horizon. The seasonal-naive baseline repeats the latest observed season.
MAE, RMSE, signed mean error (`prediction - actual`) and MASE are recorded for
the model and baseline, both in aggregate and per window and series. MASE is
scaled by the mean absolute error of the season-length-lag naïve forecast computed
from history available at that origin. It is null when that training scale is
zero or unavailable; window results identify the affected series, and
aggregate MASE is null if any included series/window value is undefined.
MAE/RMSE are rounded to two decimals; mean error and MASE are rounded to five.
Undefined numeric metrics are retained in result files and omitted from MLflow's
numeric metric log with a warning. There is no separate test window; if the
same validation results are used to select a model, its reported score can be
optimistic. Use genuinely future data for an independent evaluation when needed.
After evaluation the saved model is fitted on all available training data.
Batch prediction may use newer observations without refitting estimator weights;
MLForecast refits target transforms on the supplied history.
Pass `--metrics path/to/metrics.json` to also write aggregate metrics for DVC.

## Tracking and manifests

MLflow stores the pyfunc forecast, prediction contract, configuration and
rolling metrics. Each run also records `documentation/model_card.md` and its
machine-readable source facts in `documentation/training_facts.json`. The card
summarizes the prediction contract, fitted data, features, actual rolling
validation settings, model and seasonal-naive metrics, and optional tuning and
early stopping.
Undefined metrics appear as `N/A` in the card and `null` in the facts. For a
registered model, the same card becomes the model version description.
Documentation or description update failures fail the run and prevent a new
manifest from being published; a model version already registered is not rolled
back. MLflow also logs a PNG under `forecast/validation/` for every
series, with a separate panel for each validation origin. Each panel shows up
to two seasonal cycles of history, the observed validation horizon, the model
forecast and the seasonal-naive baseline. The dashed line marks the origin;
overlapping windows remain separate. Figure failures are logged as warnings and
do not prevent the remaining figures or model from being logged. Raw evaluation
predictions remain available in the training result but are not logged as a CSV.
MLflow also records both effective seeds, prepared-data provenance and an
optional preparation audit. A recorded model seed is only applied when the
estimator supports `random_state`.
When tuning is enabled, `forecast/tuning.json` records its selected parameters,
best MAE, trial and window counts, sampler and model seeds, and final tuning
timestamp. When forecast LightGBM early stopping is enabled,
`forecast/early_stopping.json` records its settings, iteration cap, selected
iteration, MAE and stopping-window count, including when tuning is disabled.

The run also logs `forecast/shap/one_step_estimator.png`, a bounded SHAP
beeswarm for the final fitted one-step regressor using MLForecast-generated
lag and date features, external covariates, and configured Fourier terms.
It explains the estimator's output, not the recursive
multi-step forecast or the rolling validation predictions. When target
transforms are configured, SHAP values are on the transformed estimator-output
scale; `forecast/shap/metadata.json` records that scale and the feature names.
The `forecast_shap_status` tag and `forecast/shap/failures.json` report
explanation or logging failures without preventing the forecast model from
being logged.

The forecast manifest selects the exact
logged model by run, URI and ID. Its `training` Python attribute is a
`ManifestForecast` snapshot, serialized under the `prediction` JSON key:
it records the forecasting task, series/time/target columns, frequency,
horizon, minimum history, fitted series IDs, cutoff, ordered dynamic-feature
names and Fourier specifications. It does not record feature constraints or
validator behavior.

Loading checks the name, columns, frequency, horizon and Fourier specifications
against the selected use case, and the complete snapshot against the logged
model. Frequency spelling must match exactly. Minimum history is recorded per
fitted model. Schema changes that leave feature names unchanged are not
detected by this comparison.
MLflow stores the original configuration and expanded feature specification as
artifacts; the run also records minimum history and a feature-configuration
fingerprint.

The model name is `{use_case}-forecast-model` even without registration; the
version is null unless registered. A registered forecast model has a positive
integer version. Manifest publication occurs only after the run succeeds.
Preserve both the MLflow tracking database and artifact store for loading.
Load only trusted model artifacts: MLflow models use Python serialization.

Forecast training does not automatically provide tabular tuning, promotion,
HTTP serving or monitoring. Those workflows use different contracts.
Forecasts with dynamic features need explicitly supplied future values; rolling
validation uses the feature values in each held-out window. If these are
observations rather than forecasts available at the origin, the evaluation is
an optimistic perfect-information experiment, not an operational benchmark.
Optional non-negative prediction constraints are applied after inverse target
transforms.
Timezone or daylight saving interpretation must be established by the data
owner before use. The [traffic example](../pipeline/traffic/README.md) shows
the dynamic-feature workflow.

## Code organization

The corresponding code is organized as follows:
- use case contracts: `mlkit.use_cases.forecasting`
- use case discovery: `mlkit.use_cases.registry`
- workflow configuration: `mlkit.forecasting.config`
- feature configuration: `mlkit.config.forecasting`
- prepared history: `mlkit.forecasting.data`
- UCI snapshot preparation: `mlkit.forecasting.preparation` (specifications and
  discovery) and `mlkit.forecasting.preparation_pipeline` (transformation and
  auditing); generic acquisition remains in `mlkit.data.uci`
- Fourier features: `mlkit.forecasting.features`
- evaluation-only oracle covariates: `mlkit.forecasting.oracle`
- model construction: `mlkit.forecasting.model`, using the shared estimator catalog
- rolling evaluation and history-based prediction: `mlkit.forecasting.training`
- tuning, rolling windows, and forecast metrics: `mlkit.forecasting.tuning`,
  `mlkit.forecasting.windows`, and `mlkit.forecasting.metrics`
- forecast-specific MLflow logging and model cards: `mlkit.forecasting.tracking`
  and `mlkit.forecasting.model_card`
- loading the exact forecast from its manifest: `mlkit.forecasting.model_loader`
- MLflow pyfunc prediction: `mlkit.forecasting.pyfunc`
- typed manifest contracts: `mlkit.tracking.manifest`
- separate job entry points:
    - `mlkit.forecasting.jobs.training.train_forecasting_job`
    - `mlkit.forecasting.jobs.batch.predict_forecasting_job`
