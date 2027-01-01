# Training and tuning

[MLkit](../../../README.md) | [Pipelines](../../../pipeline/README.md) |
[Models](../models/README.md) | [Tracking](../tracking/README.md)

Training reads prepared `fit`, `validation` and `test` Parquet files and split
metadata from `DATA_DIR/splits`, builds the configured model pipeline,
evaluates it, and records the run in `MLflow`. The `UseCase` contract supplies
the input features and target. Create data first using a
[pipeline](../../../pipeline/README.md) or the
[data preparation guide](../data/README.md).

For the distinct rolling-origin forecasting workflow, see the
[forecasting guide](../../../docs/forecasting.md).

## Run a training job

From the repository root, after preparing the data split for the `<use_case>`:

```bash
DATA_DIR=$PWD/data/<use_case> \
  uv run mlkit train \
  --config pipeline/<use_case>/params.yaml \
  --no-register-model
```

The configuration `pipeline/<use_case>/params.yaml` determines the use cases
* split,
* model alias and parameters,
* preprocessing,
* regression target transformation,
* tuning,
* feature selection,
* calibration,
* registration
* and promotion.

Explicit CLI options override the file; omitted options leave it unchanged.
For available options, run `uv run mlkit train --help`. Python callers can use
`mlkit.training.jobs.run_training_job` and `RuntimeSettings`.

The checked-in pipeline presets enable tuning and model registration; feature
selection varies by use case. These are configuration choices, not universal library
defaults; review the applicable `params.yaml` before running. Promotion is
separately configured and is disabled in the presets. See
[tracking](../tracking/README.md) for lifecycle behavior.

## Cohorts, tuning and selection

Optional `Optuna` **tuning** uses only the `fit` cohort. Temporal use cases use
*expanding historical folds* with equal timestamps kept together; *group-random*
cases keep each group entirely within one fold; other cases use *stratified or
shuffled random folds*.

Optional **feature selection** fits a preliminary model and measures
*permutation importance* on `validation`, then refits the final model. It
can be costly. For calibrated models only features present in every fold are
considered. No qualifying features yields an error.

`validation` data is required for every training run. **Binary threshold
selection** uses `validation`, the same cohort potentially used for feature
selection. The `test` cohort evaluates the combined procedure; repeatedly
making decisions on the same test cohort can lead to overfitting. The
`monitoring` cohort is separate.

### LightGBM early stopping

LightGBM uses an inner stopping split by default in both tuning and training.
It stops after 50 rounds without improvement in its native task loss, then
refits on the entire training partition using the selected number of trees.
The configured `n_estimators` is an upper limit, not the selected count.
The extra fit can increase runtime. Tuning still scores its outer fold using
the configured `roc_auc`, `pr_auc`, or `mae`, which can differ from the
stopping loss.

```yaml
model:
  model_alias: lgbm
  model_params:
    n_estimators: 2000
  early_stopping:
    enabled: true
    stopping_rounds: 50
```

Set `enabled: false` to use the configured number of trees without an inner
stopping split. The holdout is approximately 20% of each training partition;
group and timestamp boundaries can change its exact size. Temporal stopping
uses the latest timestamps. Each calibration fold uses its own inner split;
outer tuning folds, calibration holdouts, `validation`, and `test` are never
used for early stopping. Feature selection continues to use `validation`.
Insufficient rows, groups, timestamps, or class representation cause an error
instead of silently disabling early stopping.

For transformed regression targets, stopping loss is measured on the
transformed scale; evaluation metrics remain on the original scale. LightGBM
`dart` and conflicting native stopping, metric, or iteration-count aliases
are rejected when this feature is enabled. Selected and actually fitted tree
counts, the configured cap, loss, and patience are recorded with the training
results. The final fit can produce fewer trees if no further splits are possible.

## Regression target transformations

`target_transform.name` is `none` by default; `log`, `log1p`, `logit`, and
`custom` are available for regression only. The target transformer is fitted
within each tuning fold, and predictions are inverse-transformed before tuning
MAE, feature importance, SHAP, test metrics, batch prediction, and serving.
The fitted transformer is saved with the model.

```yaml
target_transform:
  name: logit
  lower: 0.0
  upper: 1.0
  epsilon: 0.000001
```

- `log` requires strictly positive targets and uses `exp` as its inverse.
If an inverse prediction overflows, underflows to zero, or is otherwise
non-finite, prediction fails rather than returning an invalid value.
- `log1p` accepts nonnegative targets, including zero, and uses `expm1` as its
inverse. It does **not** guarantee nonnegative predictions: an estimator can
predict a negative transformed value.
- `logit` normalizes the configured finite bounds (default 0 and 1) to the unit
interval; out-of-range training targets are rejected. Normalized values are
clipped to `[epsilon, 1-epsilon]` before the logit, so endpoints and nearby values
are not exactly recoverable. `epsilon` defaults to 0.000001, must be between 0 and
0.001, and must be large enough that `1 - epsilon` is distinguishable from 1 in
floating point. The inverse maps predictions to the configured interval;
floating-point rounding can produce an endpoint.

For `custom`, specify `forward` and `inverse` as `module:function` import
paths. Both functions must accept and return a finite, two-dimensional
single-column array of the same shape. They should be numerical inverses.
An intentionally quantizing inverse is possible when all observed target
values round-trip; it changes predictions and metrics, not just display.
For example:

```yaml
target_transform:
  name: custom
  forward: numpy:log1p
  inverse: numpy:expm1
```

## Calibration and class selection

* `calibration.method` accepts `none`, `sigmoid`, or `isotonic`; the library
default is `none`.
* **Temporal calibration** uses *expanding historical folds*.
* **Non-temporal calibration** uses *stratified folds*.
* **Binary decisions** use an *F1-maximizing threshold* (`max_f1`) selected on `validation`.
* **Multiclass decisions** use the *highest probability* (`argmax`).

[Evaluation](../evaluation/README.md) describes the resulting metrics and reliability diagrams.

## Seeds and parallelism

The root `random_state` is the fallback for a run. Component seeds may
override it in the YAML or on the CLI; explicit CLI arguments take
precedence. `inherit` clears a component override. Seeds are integers from
0 to 4294967295. Split metadata records the actual split seed, while `MLflow`
records effective *training* and applicable *model* seeds. Identical
seeds do not guarantee identical results across environments, and *parallel
`Optuna` trials may be nondeterministic*.
Forecasting uses the training seed for Optuna and SHAP sampling and the model
seed for estimators that support `random_state`.. See the
[forecasting guide](../../../docs/forecasting.md) for its configuration and CLI.

`training.n_jobs` or `--n_jobs` controls the *CPU job budget*: positive integers
or `-1` for all available CPUs; the library default is `1`. **Parallelism is
applied at the outermost operation** in each training phase to avoid nested
oversubscription. See [pipeline reproducibility](../../../pipeline/README.md)
and [runtime configuration](../serving/README.md#runtime-configuration).
