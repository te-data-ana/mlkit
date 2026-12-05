# Training and tuning

[MLkit](../../../README.md) | [Pipelines](../../../pipeline/README.md) |
[Models](../models/README.md) | [Tracking](../tracking/README.md)

Training reads prepared `fit`, `validation` and `test` Parquet files and split
metadata from `DATA_DIR/splits`, builds the configured classifier pipeline,
evaluates it, and records the run in `MLflow`. The `UseCase` contract supplies
the input features and target. Create data first using a
[pipeline](../../../pipeline/README.md) or the
[data preparation guide](../data/README.md).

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
* classifier,
* preprocessing,
* tuning,
* feature selection,
* calibration,
* registration
* and promotion.

Explicit CLI options override the file; omitted options leave it unchanged.
For available options, run `uv run mlkit train --help`. Python callers can use
`mlkit.train.run_training_job` and `RuntimeSettings`.

The checked-in pipeline presets enable tuning, feature selection, and model
registration. These are configuration choices, not universal library
defaults; review the applicable `params.yaml` before running. Promotion is
separately configured and is disabled in the presets. See
[tracking](../tracking/README.md) for lifecycle behavior.

## Cohorts, tuning and selection

Optional `Optuna` **tuning** uses only the `fit` cohort. Temporal use cases use
*expanding historical folds* with equal timestamps kept together; other cases
use *stratified random folds*.

Optional **feature selection** fits a preliminary model and measures
*permutation importance* on `validation`, then refits the final model. It
requires all classes in `validation` and can be costly. For calibrated
models only features present in every fold are considered. No qualifying
features yields an error. Parameters are not retuned after selection.

`validation` data is required for every training run. **Binary threshold
selection** uses `validation`, the same cohort potentially used for feature
selection. The `test` cohort evaluates the combined procedure; repeatedly
making decisions on the same test cohort can lead to overfitting. The
`monitoring` cohort is separate.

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
records effective *training* and applicable *classifier* seeds. Identical
seeds do not guarantee identical results across environments, and *parallel
`Optuna` trials may be nondeterministic*.

`training.n_jobs` or `--n_jobs` controls the *CPU job budget*: positive integers
or `-1` for all available CPUs; the library default is `1`. **Parallelism is
applied at the outermost operation** in each training phase to avoid nested
oversubscription. See [pipeline reproducibility](../../../pipeline/README.md)
and [runtime configuration](../serving/README.md#runtime-configuration).
