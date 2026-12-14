# Experiment tracking and model lifecycle

[MLkit](../../../README.md) | [Training](../training/README.md) |
[Serving](../serving/README.md)

* `MLflow` records training runs, parameters, metrics, models, and artifacts.
* Training names *experiments* `{use_case}-{split_name}` and *registered models* `{use_case}-model`.
* `DVC` tracks pipeline inputs and outputs separately; see
[pipeline reproducibility](../../../pipeline/README.md#data-and-reproducibility).

Forecasting uses a separate MLflow pyfunc model and typed forecast manifest
rather than the tabular sklearn loader and manifest described below. See the
[forecasting guide](../../../docs/forecasting.md#tracking-and-manifests).

## Runs and artifacts

Successful training runs include
* a fitted `scikit-learn` pipeline,
* original and resolved configuration,
* split and feature metadata,
* metrics,
* a reliability diagram for classification and
* a generated Markdown model card and its source facts.

Depending on the run, artifacts also include
* SHAP plots,
* feature-selection details and
* a training manifest.

SHAP failure is recorded and does not stop training.
Monitoring runs can log report CSVs and cohort/model metadata.

With the default tracking database, browse runs with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///tracking_local/mlflow.db
```

The UI defaults to `http://127.0.0.1:5000`. Override the URI when using
another tracking location. Tracking metadata and artifact files are separate
state: preserve both the database in `TRACKING_DIR` and files in
`ARTIFACT_DIR` to retain local runs across machines. See
[runtime configuration](../serving/README.md#runtime-configuration).

## Registration and promotion

Registration and promotion are independent settings; library defaults are
disabled, while the provided pipeline presets enable registration and disable
promotion. CLI overrides include `--register-model`, `--no-register-model`,
`--promote-model`, and `--no-promote-model`. A registered model receives
an immutable version.

For **classification**, promotion compares a configured weighted score:
ROC AUC, PR AUC and F1 contribute positively, Brier score and calibration error
are inverted.

For **regression**, promotion instead compares held-out MAE: lower is better
and `promotion.min_delta` is in target units.

A candidate must exceed the `champion` by `promotion.min_delta`.
The previous champion is retained under `former_champion`. Older champions
missing configured metrics are not comparable/automatically replaced.

All comparisons check the use case, task, target contract, split name and
recorded split metadata. Split metadata does not prove that the underlying
data is identical.

Inspect and resolve an existing champion deliberately before establishing a
new one; the training job never removes or replaces an incompatible alias
automatically.

## Manifests and model cards

A **training manifest** identifies
* the run,
* exact logged model URI and ID,
* optional registered version,
* use case, task and target column,
* a serializable snapshot of target values or continuous-target constraints.

**Classification manifests** additionaly record
* target classes,
* decision strategy and
* binary threshold.

It can select an unregistered logged model for batch prediction or serving,
avoiding dependence on a mutable alias. Serving checks the model, run and
prediction contract against `MLflow` and the selected use case; registered
models also have their version checked. Monitoring requires a registered
version.

Every successful run has a **model card** derived from training facts,
including when registration and manifest writing are disabled.

Training finalizes the `MLflow` run before atomically publishing a local
manifest. Registry changes and run logging are not transactional: if a
later step fails, registration or alias changes may already have occurred
and are not automatically rolled back. Inspect the error log and registry
before retrying.
