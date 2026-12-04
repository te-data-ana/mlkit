# MLkit

A local-first classification MLOps project, with multiple included use cases.
It demonstrates data preparation and validation, model tuning, training and
promotion, batch and HTTP inference, and model, data, and service monitoring.

The project uses scikit-learn pipelines for feature engineering and prediction,
MLflow for experiments and the model registry, DVC for reproducible data and
evaluation pipelines, and FastAPI for serving.

## Quick start

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

Install the project and its development dependencies, then check the CLI.
Include the notebook group to run the included analysis notebooks:

```bash
uv sync --group notebooks
uv run mlkit --help
```

Run the test suite:

```bash
uv run pytest
```

Training requires prepared fit, validation and test Parquet files and their
metadata under `data/<use_case>/splits`.
Follow the data preparation and training workflows below to create them. The
repository does not include the raw CSV contents; see
[DVC experiments](#reproduce-an-out-of-time-experiment)
for how to obtain and track those local inputs.

## Workflows

### Inspect and select model features

The feature diagnostics operate on transformed model features, including
engineered and one-hot encoded columns. Feature selection is optional in
training; the following standalone example uses a selection holdout separate
from the fit set, then refit and assess the selected model on an untouched
test set:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from mlkit.evaluation import permutation_feature_importance, shap_beeswarm
from mlkit.models import IdentityFeatureBuilder, build_classifier_pipeline
from mlkit.training import build_selected_pipeline, select_influential_features

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_develop, X_test, y_develop, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_fit, X_select, y_fit, y_select = train_test_split(
    X_develop, y_develop, test_size=0.25, stratify=y_develop, random_state=42
)
pipeline = build_classifier_pipeline(
    LogisticRegression(max_iter=1000), IdentityFeatureBuilder()
).fit(X_fit, y_fit)
importance = permutation_feature_importance(pipeline, X_select, y_select)[0]
selection = select_influential_features(importance, threshold=0.0)
selected_pipeline = build_selected_pipeline(pipeline, selection).fit(X_fit, y_fit)
test_auc = roc_auc_score(y_test, selected_pipeline.predict_proba(X_test)[:, 1])
plots = shap_beeswarm(pipeline, X_fit, X_select, max_background=10, max_samples=10)
plots[0].figure.savefig("beeswarm.png")
```

Permutation importance defaults to ROC AUC (macro one-vs-rest for multiclass)
and accepts another scikit-learn scorer. A positive mean score decrease is a
configurable heuristic, not a significance test, causal explanation, or
guarantee that refitting preserves quality; correlated features can mask each
other. Repeat the final evaluation on data not used for selection.

SHAP beeswarms explain class probabilities using a sampled background; choose
`class_label` explicitly for multiclass models. Computation can be expensive,
so `max_background` and `max_samples` bound the sampled rows. Calibrated
ensembles return separate results for each fitted fold, not an explanation of
the ensemble as a whole. Folds can have different transformed names: choose a
compatible subset deliberately before refitting, since missing selected names
raise an error. Plots are returned as Matplotlib figures; callers should close
them when finished.

### Prepare data and create a time-based split

Raw input CSVs belong in `data/<use_case>/raw`. The helper below assigns dates
from the requested range to rows and writes an enriched CSV in the same
directory. Prepare both training and inference cohorts so the partitioned
dataset covers the full out-of-time window:

```bash
uv run python -m mlkit.data.manipulation \
  --use_case churn \
  --input_csv customer_churn_dataset-training.csv \
  --output_csv training.csv \
  --start_date 2025-01-01 \
  --end_date 2025-12-01

uv run python -m mlkit.data.manipulation \
  --use_case churn \
  --input_csv customer_churn_dataset-inference.csv \
  --output_csv inference.csv \
  --start_date 2026-01-01 \
  --end_date 2026-06-01
```

`prepare-data` validates a CSV and writes it as a month-partitioned Parquet
dataset under `data/<use_case>/partitioned`. The input argument is a filename
under `data/<use_case>/raw`. Prepare both enriched files:

```bash
uv run mlkit prepare-data --input_csv training.csv --use_case churn
uv run mlkit prepare-data --input_csv inference.csv --use_case churn
```

Optionally add `--deduplicate` to remove exact duplicate loaded source rows
after validation. All source columns, including targets and columns later
filtered out, participate in the comparison; the first occurrence is kept.
Duplicates are retained by default because identical rows can represent
distinct observations.

Create chronological cohorts from an optional inclusive extraction window:

```bash
uv run mlkit create-split \
  --dataset_name partitioned \
  --use_case churn \
  --start_date 2025-04-01 \
  --end_date 2026-06-30 \
  --validation_fraction 0.1 \
  --test_fraction 0.1 \
  --monitoring_fraction 0.1 \
  --split_name temporal-70-10-10-10
```

This writes `<split_name>_fit.parquet`, `<split_name>_validation.parquet`,
`<split_name>_test.parquet`, `<split_name>_monitoring.parquet`, and
`<split_name>.json` under `data/<use_case>/splits`. Training checks the
metadata and file counts. The same metadata is logged with `split_` MLflow
parameter names and in the run's training facts. Python callers receive an
immutable `SplitMetadata` model.

The three fractions refer to the full input and each defaults to 0.1; fit
receives the remainder. Monitoring may be zero, in which case an empty
monitoring file is still written. Every nonempty cohort must contain both
binary classes. A random use case accepts `--input_parquet` and a split
`--random_state`. For temporal use cases, cohorts are ordered fit, validation,
test, monitoring, and equal timestamps stay together. Boundaries approximate
row fractions; large timestamp groups can cause substantial differences.
Metadata records both requested and actual fractions.
Start and end dates must be supplied together, or omitted to use all input.

### Reproduce an out-of-time experiment

The [churn pipeline](pipeline/churn/dvc.yaml) adds the selected use case's
time column, prepares partitioned data, creates a time split, trains a model,
then scores the held-out cohort. The top-level `use_case` parameter selects a
registered contract for preparation, splitting, training, and scoring.
Training reads the same experiment file used by DVC. DVC
tracks stage inputs and outputs; MLflow stores runs, metrics, model artifacts,
and registered versions. Keep each use case's pipeline and parameters together
under `pipeline/`, and use explicit pipeline paths when reproducing a workflow.

Optuna tuning is disabled by default in the DVC pipeline; opt in for a run with
`tuning.enabled=true`.

The `data/<use_case>/manifests` and `data/<use_case>/predictions` directories
are persistent DVC outputs. Manifest files are named by
`{use_case}-{classifier}-{split}`; the prediction dataset path uses
`{use_case}_{classifier}_{split}`. Repeating a pipeline combination reuses its
output paths; it does not create a separate archive for each run.

The [churn parameters](pipeline/churn/params.yaml) select
the `churn` use case and configures a 70/10/10/10 temporal split within an
inclusive date window, using the `lr` classifier. Provide the configured training
and inference CSVs under `data/<use_case>/raw` before running the pipeline:

```bash
uv run dvc repro pipeline/churn/dvc.yaml
uv run dvc status
```

The churn, diabetes, phishing, mushroom and students parameter presets specify
a root `random_state` and five component overrides:

```yaml
random_state: 42
seeds:
  preparation: inherit
  split: inherit
  training: inherit
  classifier: inherit
  monitoring: inherit
```

Replace `inherit` with an integer to vary a component independently. The
preparation seed controls synthetic churn reference dates; the split seed
controls random dataset cohorts; the training seed controls Optuna and random
CV folds, including calibration; the classifier seed applies to estimators
supporting `random_state`; and the monitoring seed controls sample simulation.
Temporal splits and temporal CV do not use a seed. DVC tracks the root and
relevant override for each stage. For example, keep phishing cohorts fixed
while varying the other inherited seeds with:

```bash
uv run dvc exp run --name phishing-new-seed \
  --set-param pipeline/phishing/params.yaml:random_state=123 \
  --set-param pipeline/phishing/params.yaml:seeds.split=42 \
  pipeline/phishing/dvc.yaml
```

The churn monitoring pipeline uses the same parameter preset:

```bash
uv run dvc repro pipeline/churn/monitoring/dvc.yaml
```

Use the explicit pipeline path when switching workflows. Each pipeline file
sets its working directory to the repository root, while the parameter preset
it reads is tracked as a stage parameter.

To add or update the local source files tracked by DVC, run:

```bash
uv run dvc add \
  data/churn/raw/customer_churn_dataset-training.csv \
  data/churn/raw/customer_churn_dataset-inference.csv
```

Commit the generated `.dvc` pointers, not the CSV contents.

Add the pipeline and parameter files to Git so DVC can include them in its
experiment workspace. Then run another split/classifier combination as a
named DVC experiment:

```bash
uv run dvc exp run --name churn-12m-oot \
  --set-param pipeline/churn/params.yaml:use_case=churn \
  --set-param pipeline/churn/params.yaml:model.classifier=lr \
  --set-param pipeline/churn/params.yaml:split.name=temporal-70-10-10-10 \
  --set-param 'pipeline/churn/params.yaml:split.start_date="2025-04-01"' \
  --set-param pipeline/churn/params.yaml:split.test_fraction=0.1 \
  --set-param 'pipeline/churn/params.yaml:split.end_date="2026-06-30"' \
  --set-param pipeline/churn/params.yaml:calibration.method=isotonic \
  --set-param pipeline/churn/params.yaml:training.n_jobs=4 \
  --set-param pipeline/churn/params.yaml:tuning.enabled=true \
  --set-param pipeline/churn/params.yaml:registration.enabled=true \
  pipeline/churn/dvc.yaml
```

The `use_case` parameter in [churn's configuration](pipeline/churn/params.yaml)
selects the registered contract. Training derives the MLflow experiment name as
`{use_case}-{split_name}` and registry model name as `{use_case}-model`.
A registered model receives no alias until it is promoted; successful promotion
assigns the `champion` alias.
To add another use case, put its parameter file at `pipeline/<use_case>/params.yaml`
and its DVC pipeline in `pipeline/<use_case>/dvc.yaml`. Put monitoring stages in
`pipeline/<use_case>/monitoring/dvc.yaml`. Use the selected pipeline's explicit
path with `dvc repro` or `dvc exp run`.

`model.classifier` selects a catalog entry; `model.classifier_params` overrides
its defaults. Choose parameters compatible with the selected classifier.
`calibration.method` selects calibration; its library default is `none`.
`training.n_jobs` controls the total CPU job budget:
use a positive integer or `-1` for all available CPUs, the default is `1`. Only
the outermost operation in each training phase uses this budget, nested
estimators use only one job to avoid oversubscription.

Set `tuning.enabled` to `true` to enable Optuna tuning with the configured budget.
`registration.enabled` and `promotion.enabled` control model lifecycle actions.
**The provided pipeline configurations enable registration**, including when
used by direct CLI or Python calls. Use `--no-register-model` to disable it.
The pipeline scores the logged MLflow model
artifact, using the exact registered version from the manifest when registration
is enabled.

The source CSVs are represented in Git by `.dvc` pointer files, not by their
contents. This repository has no DVC remote, so a fresh clone must be supplied
with the CSVs locally; `dvc pull` cannot retrieve them. Likewise, the SQLite
MLflow database and artifact directory are local. Cross-machine reproduction
requires sharing both DVC data and MLflow tracking/artifacts.

### PhiUSIIL phishing workflow

The [phishing pipeline](pipeline/phishing/dvc.yaml) downloads UCI dataset 967
using `ucimlrepo` (the `datasets` optional dependency extra), snapshots its
feature and target DataFrames and metadata, and creates a seeded, stratified
80% training / 10% test / 10% monitoring split. Model inputs are the dataset's
50 precomputed numeric URL and webpage features; raw URL, domain, TLD and
page-title text are not model inputs. Some source features are derived
probabilities or similarity scores and may contain information from the dataset
construction process. The UCI labels are inverted: `1` means phishing and `0`
means legitimate, so positive-class probabilities and metrics refer to phishing.

UCI snapshot preparation is shared across datasets. It saves UCI identifier
columns separately when available, normalizes identifier, feature and target
names, and retains all columns by default, including multiple or non-binary
targets. Snapshots without identifiers remain supported. Supply `--use_case`
to validate and filter with an existing single-target classification contract.
To map target values, `--map-target` accepts a normalized target name and JSON
scalar source and result values; repeat for every value mapping. The phishing
pipeline explicitly uses `--map-target label 0 1 --map-target label 1 0`.

```bash
uv run --extra datasets mlkit fetch-and-prepare-uci \
  --dataset-id 967 \
  --snapshot-dir data/phishing/raw/uci \
  --output-path data/phishing/prepared.parquet \
  --use_case phishing \
  --map-target label 0 1 \
  --map-target label 1 0
```

For string labels, quote JSON strings in the shell, for example
`--map-target species '"setosa"' 0`. The combined command fetches a fresh
snapshot each time it runs. The separate DVC `create_split` stage reuses the
prepared Parquet output when only split parameters change.

The optional `--deduplicate` flag removes duplicate source identifier,
feature-and-target rows from the prepared output, but not from the saved
snapshot. Comparison occurs before target mapping and use-case filtering; rows
that become identical only after these transformations are retained. The
DataFrame index is ignored, and the first occurrence is kept.

```bash
uv run dvc repro pipeline/phishing/dvc.yaml
uv run dvc repro pipeline/phishing/monitoring/dvc.yaml
```

The [phishing parameters](pipeline/phishing/params.yaml) select training and
monitoring settings. The phishing use-case contract selects stratified random
cross-validation for optional tuning and calibration. Threshold selection uses
a separate portion of the training data, and the final model is fitted only on
the remaining portion.
Test metrics are evaluated on a separate random test set (out-of-sample data).
The monitoring pipeline uses test predictions as reference and the independent
monitoring cohort for simulated API traffic. Test predictions are stored in the
timestamp-free dataset directory
`data/phishing/predictions/phishing_<classifier>_<split_name>` and used directly
as an undated reference. The reference summary has six reproducibly shuffled
baseline chunks without observation dates. API sample dates are simulated,
so drift results are only a workflow demonstration. Monitoring serves 1,000
records without replacement and therefore needs at least 1,000 monitoring rows.
Monitoring requires a registered model (`registration.enabled: true`).
Phishing API responses, logs, and monitoring datasets use `timestamp` for event
time.

The acquisition stage records a local snapshot; DVC cannot detect upstream
changes automatically. To deliberately refresh it and downstream stages, run
`uv run dvc repro --force pipeline/phishing/dvc.yaml:fetch_and_prepare_uci`
followed by `uv run dvc repro pipeline/phishing/dvc.yaml`. Keep the DVC lock
and cache for the snapshot; fetching a later snapshot is not guaranteed to
reproduce an older run. The data and local MLflow artifacts are not committed.

Dataset attribution: Prasad, A. and Chandra, S. (2024),
*PhiUSIIL Phishing URL (Website)*,
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
[associated paper](https://doi.org/10.1016/j.cose.2023.103545).

### Students' dropout and academic success workflow

The [students pipeline](pipeline/students/dvc.yaml) snapshots UCI dataset 697.
Its target labels are `0` for Dropout, `1` for Enrolled, and `2` for Graduate
at the end of the normal course duration. The 36 inputs include demographic,
academic and economic variables, including first- and second-semester results;
this is not an enrollment-time prediction. Integer-coded nominal variables are
treated as categorical, while binary variables, counts and grades are numeric.
The dataset is imbalanced, particularly for Enrolled.

Multiclass predictions select the highest-probability class and expose
probabilities for every class. API responses and events use a
`predicted_probabilities` mapping; batch and ingested datasets use
`predicted_probability_0`, `predicted_probability_1`, and
`predicted_probability_2`. Multiclass ROC AUC, average precision, precision,
recall and F1 use macro averaging over classes. Brier score is half the mean
sum of squared one-hot probability errors, and calibration error is the mean
of classwise one-vs-rest expected calibration errors.

```bash
uv run dvc repro pipeline/students/dvc.yaml
uv run dvc repro pipeline/students/monitoring/dvc.yaml
```

The [parameters](pipeline/students/params.yaml) configure a stratified split and
training. The monitoring pipeline samples 400 records from the independent
monitoring cohort; API timestamps are simulated.
See the [data layout](data/students/README.md).
The simulation logs input features; disable logging if PII data is used.
DVC does not detect upstream UCI changes: force `fetch_and_prepare_uci` and
reproduce downstream stages to refresh the snapshot. Keep the DVC locks and
cache to reproduce an older snapshot; local data and MLflow artifacts are not
committed.

This demonstration must not be used to make automated decisions about students.
The dataset includes demographic information from a single institution and
requires careful assessment of fairness and suitability.

Dataset attribution: Realinho, V., Vieira Martins, M., Machado, J. and
Baptista, L. (2021), *Predict Students' Dropout and Academic Success*,
[UCI Machine Learning Repository](https://doi.org/10.24432/C5MC89),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Secondary Mushroom workflow

The [mushroom pipeline](pipeline/mushroom/dvc.yaml) snapshots UCI dataset 848
and maps `class` to `0` for poisonous or unknown edibility and `1` for edible.
Its 20 inputs comprise three measurements and 17 categorical characteristics.
Missing values in the nine nullable categorical fields remain null in prepared
data and API requests, and are represented as a separate category inside the
model. Categorical codes are validated against UCI descriptions and observed
dataset codes. The [mushroom parameters](pipeline/mushroom/params.yaml) configure
stratified splits, training, and monitoring.

```bash
uv run dvc repro pipeline/mushroom/dvc.yaml
uv run dvc repro pipeline/mushroom/monitoring/dvc.yaml
```

The [data layout](data/mushroom/README.md) contains local snapshots, predictions
and monitoring outputs. DVC cannot detect upstream dataset changes; force the
`fetch_and_prepare_uci` stage to refresh the snapshot, then reproduce dependent
stages. Keep the resulting DVC lock and cache to reproduce an older snapshot.

This dataset describes simulated mushrooms; this workflow must not be used to
decide whether a mushroom is safe to eat.

Dataset attribution: Wagner, D., Heider, D. and Hattab, G. (2021),
*Secondary Mushroom*, [UCI Machine Learning Repository](https://doi.org/10.24432/C5FP5Q),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### CDC diabetes workflow

The [diabetes pipeline](pipeline/diabetes/dvc.yaml) uses the shared UCI
snapshot preparation with dataset 891. The 21 input fields include binary
indicators, BMI, unhealthy-day counts, and ordered general-health, age,
education and income codes. The last four are validated as integer codes and
one-hot encoded by the model; binary indicators remain numeric. UCI's `id` is
preserved as integer metadata and used as an index for sample serving, not as a
model input. The `diabetes_binary` target is not remapped: `0` means no diabetes
and `1` means prediabetes or diabetes. This is a workflow demonstration, not
a clinical diagnostic tool.

The [diabetes parameters](pipeline/diabetes/params.yaml) configure a stratified random
split, training and monitoring. The separate monitoring pipeline requires model
registration and scores the monitoring cohort in a batch, using the undated
test predictions as its reference. The batch timestamp is the prediction time,
not the time the source data was collected. Its dtype-based drift analysis treats
the four raw integer category codes as numerical, unlike model preprocessing.
The data contains health and demographic information and should be protected
appropriately. See the [data layout](data/diabetes/README.md).

```bash
uv run dvc repro pipeline/diabetes/dvc.yaml
uv run dvc repro pipeline/diabetes/monitoring/dvc.yaml
```

These commands download the dataset, train and register a model, and create
local data, tracking artifacts and DVC lockfiles. To refresh the UCI snapshot,
force `pipeline/diabetes/dvc.yaml:fetch_and_prepare_uci` and reproduce the
downstream stages again. Refresh older snapshots to obtain IDs for sample
serving. DVC cannot detect upstream dataset changes.

Dataset attribution: *CDC Diabetes Health Indicators* (2017),
[UCI Machine Learning Repository](https://doi.org/10.24432/C53919).
UCI directs users to the
[original dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
for licensing and acknowledgment terms.

### Train and evaluate a model

Training reads prepared Parquet files from `data/<use_case>/splits`, builds
and fits the configured pipeline, evaluates it on the test split, and logs the
run to MLflow.

```bash
DATA_DIR=$PWD/data/churn uv run mlkit train \
  --config pipeline/churn/params.yaml \
  --no-register-model
```

Config paths may be absolute or relative to the current working directory. The
experiment configuration selects the use case, split, classifier,
preprocessing, calibration, tuning and lifecycle settings. Explicit CLI
options override file values; omitted options leave them unchanged.
The configured use case selects the data contract,
with model input `feature_columns` derived from its
[Pydantic feature schema](#pydantic-feature-schema). Required
features must be present in the fit, validation and test cohorts.

Training experiment names are derived from use case and split name, registry
model names from the use case.

See [use case specifications](#use-case-specifications) for how to define a
use case and
[model configuration and tracking reference](#model-configuration-and-tracking-reference)
for configuration details and model behavior.

Python callers can set the same explicit per-run overrides:

```python
from pathlib import Path
from mlkit.config import RuntimeSettings
from mlkit.train import run_training_job

run_training_job(
    config_file="pipeline/churn/params.yaml",
    settings=RuntimeSettings(data_dir=Path("data/churn")),
    register_model=False,
    promote_model=False,
    calibration_method="sigmoid",
    n_jobs=4,
)
```

#### Tune hyperparameters

Optuna tuning is disabled in the provided configs. To enable it,
choose a classifier with a catalog search space, set `tune_model=True` in a
Python call (or pass `--tune-model` in the CLI) and configure the search
budget in the experiment YAML:

```yaml
random_state: 26

tuning:
  enabled: true
  n_trials: 64
  n_splits: 4
  metric: roc_auc
```

For use-cases with "temporal" dimension, tuning uses deterministic
expanding-window cross-validation on the fitting cohort.
Rows with the same timestamp stay in the same fold. The time column must be
present, and every fold must contain both target classes.
Use-cases without "temporal" dimension use stratified random folds instead. The
validation, test and monitoring cohorts are excluded from tuning.

#### Select features and log SHAP plots

Feature selection is disabled by default. Set `feature_selection.enabled: true`,
pass `--select-features` or use `select_features=True`; use
`--no-select-features` to override it off. After optional tuning, training fits
a preliminary model on the fit cohort and measures permutation importance on
validation. It selects transformed features whose mean score decrease exceeds
`feature_selection.threshold` (default `0.0`), then refits the final model.
The scorer is binary ROC AUC or multiclass one-vs-rest ROC AUC, and
`feature_selection.n_repeats` defaults to 5. Permutations use `n_jobs`. For
calibrated models, only features present in every fold are considered, using
their average fold importance; no qualifying features is an error. Selection
adds a model fit and can be costly. The tuning CV score describes the
full-feature model, and parameters are not retuned after selection.

The validation cohort must be nonempty for every training run, including
multiclass runs. Feature selection requires every target class in validation.
Binary threshold selection reuses validation after selection. Test metrics
assess the combined procedure, but repeated decisions based on the same test
cohort can contribute to overfitting.

Training logs SHAP beeswarm plots using fit rows for background and validation
rows for explanation, once per calibrated fold and, for multiclass, per class.
`shap.max_background` and `shap.max_samples` default to 25; `shap.max_display`
defaults to 10. Smaller sample limits reduce computation, which still scales
with transformed features, classes and folds. Display limits alone do not
reduce SHAP calculation. The `shap_status` MLflow tag records success or
failure; plot failures are logged and do not stop training.

### Generate batch predictions

Batch prediction validates input data and loads the selected model. Use a
training manifest, an explicit model name and version, or set `MODEL_NAME` to
select a registered model and its configured alias. A training manifest
identifies the logged MLflow model and prediction threshold, whether or not
that model is registered.

For CSV input, the input filename is resolved under `DATA_DIR/raw` and relative
output names are written under `DATA_DIR/csv_predictions`:

```bash
DATA_DIR=$PWD/data/churn \
uv run mlkit batch-predict \
  --use_case churn \
  --input_csv inference.csv \
  --output_csv predictions_inference.csv \
  --index_col customer_id
```

For Parquet input, file and dataset names are relative to `DATA_DIR`. Date
bounds must be provided together or omitted together; a date-only end bound
includes that calendar day. Existing output partitions for the months in the
result are replaced.

```bash
DATA_DIR=$PWD/data/churn \
uv run mlkit batch-predict \
  --use_case churn \
  --input_dataset partitioned \
  --start_date 2026-06-01 \
  --end_date 2026-06-30 \
  --output_dataset batch_predictions
```

The timestamp defaults to the selected use case's time column. For a use case
without one (such as phishing), input is read without timestamps and output is
an unpartitioned dataset directory containing `data.parquet`.
Use `--timestamp_column` to explicitly select a timestamp for partitioning.
Use `--add_prediction_timestamp` to add a single UTC prediction time under the
use case's event-time column when it is absent; existing event times are retained.
This does not change the default output partitioning and does not indicate when
source data was collected. Date bounds still require timestamps in the input.
The default output dataset is `batch_predictions`. The result includes the
input features, one `predicted_probability_<class>` column per class,
`predicted_class`, the binary `threshold`, and `model_version`.

To score a specific model version, pass both its registered name and version.
Alternatively, pass a manifest path relative to `DATA_DIR`:

```bash
DATA_DIR=$PWD/data/churn \
uv run mlkit batch-predict \
  --use_case churn \
  --input_dataset splits/temporal-70-10-10-10_test.parquet \
  --output_dataset predictions/rf_temporal-70-10-10-10 \
  --model_manifest manifests/churn-rf-temporal-70-10-10-10.json
```

The manifest option cannot be combined with `--model_name` or
`--model_version`.

### Serve predictions over HTTP

Start the FastAPI service locally. Set `MODEL_NAME` to a registered model name
derived from its use case name, or use `--model_manifest` to select the exact
model recorded by a training manifest (including unregistered runs). The
selected model must have been trained for the selected use case; mismatches
prevent readiness:

```bash
DATA_DIR=$PWD/data/churn MODEL_NAME=churn-model \
  uv run mlkit serve --use_case churn --host 127.0.0.1 --port 8000 --reload
DATA_DIR=$PWD/data/churn uv run mlkit serve --use_case churn --model_manifest manifests/churn-lr-temporal-70-10-10-10.json
```

The service loads the selected model once per process. Its
`/health` endpoint is a liveness check; `/ready` reports whether a model loaded
successfully. If model loading fails, the process remains live, but `/ready`
and `/predict` return `503` until it is restarted with a valid model
configuration.

```bash
curl http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/ready
```

Send a record to `/predict`:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 42,
    "tenure": 18,
    "usage_frequency": 12,
    "support_calls": 2,
    "payment_delay": 0,
    "last_interaction": 7,
    "total_spend": 1250.50,
    "gender": "Female",
    "subscription_type": "Standard",
    "contract_length": "Annual"
  }'
```

An optional `timestamp` query parameter can override the inference time. The
response and prediction/error logs use the use-case's time column when set,
or `timestamp` otherwise; the generated API schema reflects that field name.
Prediction responses and logs expose a `predicted_probabilities` mapping for
every class, including both binary classes. Binary class decisions use the
trained threshold; multiclass decisions use the highest probability.

The API uses the `MODEL_NAME` and `MODEL_ALIAS` settings (or an explicit model
version) to load a registered model. The interactive API reference is available
at <http://127.0.0.1:8000/docs>.

For sample-based API checks, the helper samples either `--input_csv` (resolved
under `DATA_DIR/raw`) or `--input_parquet` (resolved under `DATA_DIR`).
It sends each row to the service and writes predictions with the input features
to `DATA_DIR/sample_predictions`:

```bash
uv run python -m mlkit.serving.serve_samples \
  --use_case churn \
  --input_csv inference.csv \
  --model_name churn-model \
  --model_version 1 \
  --sample_size 2000 \
  --random_state 42 \
  --timestamp 2026-09-01 \
  --drop_columns churn reference_date
```

### Monitor model and service behavior

The `monitor` command compares labeled reference data with scored batch data or
API prediction logs for model versions present in both cohorts. Prefer a
held-out or out-of-time reference cohort over in-sample training predictions.

Monitor scored CSV files:

```bash
uv run mlkit monitor \
  --use_case churn \
  --reference_csv data/churn/predictions/predictions_training.csv \
  --analysis_csv data/churn/predictions/predictions_inference.csv
```

Monitor the configured API prediction and error logs:

```bash
uv run mlkit monitor \
  --use_case churn \
  --reference_csv data/churn/predictions/predictions_training.csv \
  --api
```

Reports are written under `DATA_DIR/monitoring` by default. Use `--output_dir`
to choose another location. API logs can be selected explicitly with
`--prediction_log` and `--error_log`.

Monitoring can also use already-scored partitioned datasets under `DATA_DIR`:

```bash
uv run mlkit monitor \
  --use_case churn \
  --reference_dataset train_predictions \
  --analysis_dataset api_predictions \
  --error_dataset api_errors \
  --source_reference batch \
  --source_analysis api \
  --output_dir data/churn/monitoring
```

Dataset names are relative to `DATA_DIR`. Supply both reference and analysis
datasets, and set each source to `batch` or `api`; the default analysis source
is `api`. Datasets must contain `predicted_class`, a
`predicted_probability_<class>` column for every class, and `model_version`.
Reference labels must cover all classes; model features are needed for drift
analysis. Error datasets are optional.

Each input with a populated event-time column is grouped into calendar months,
including API events for a use case without a configured time column. An
undated reference is divided into six balanced, randomly assigned chunks per
model version using a fixed seed. Undated analysis forms one chunk. Partially
missing timestamps are rejected. The report identifies every chunk with
`period`, `model_version`, and `chunk`; the event-time column is blank for
undated chunks.

Monitoring reports include prediction counts, average probabilities, and
predicted rates per class. Depending on available data, they also include:

- measured precision, recall, ROC AUC, and observed class rates when labels
  are available;
- NannyML confidence-based performance estimates when analysis labels are
  unavailable and the reference data is labeled;
- feature drift alert counts when the required features are present and the
  reference and analysis periods do not overlap; and
- API request counts, error rates, and successful/failed request latency
  percentiles for API-sourced chunks when latency data is available.

Reference API latency is reported when available; reference request totals
and error rates are unavailable because reference error events are not supplied.

The CSV report is named `monitoring_summary_batch.csv` or
`monitoring_summary_api.csv`, depending on the analysis source.

For repeatable cohort selection and MLflow tracking, the separate
[monitoring pipeline](pipeline/churn/monitoring/dvc.yaml) uses settings from
[pipeline/churn/params.yaml](pipeline/churn/params.yaml):

```bash
uv run dvc repro pipeline/churn/monitoring/dvc.yaml:monitor
```

This writes a scenario-specific report under
`data/<use_case>/monitoring/<name>` and logs the report, cohort names, and model
version as an MLflow monitoring run. Choose non-overlapping time periods when
drift metrics are required.

API prediction and error logs can be converted into month-partitioned Parquet
datasets. Select the use case so its time column is used for partitioning. By
default, these commands read the configured JSONL logs under
`data/<use_case>/api_logs` and write to `data/<use_case>/api_predictions` and
`data/<use_case>/api_errors`:

```bash
uv run mlkit ingest-prediction-logs --use_case churn
uv run mlkit ingest-error-logs --use_case churn
```

Re-ingestion replaces existing partitions for the months represented in the
logs. Use `--dataset_name` or `--timestamp_column` to override the destination
dataset or partition timestamp.


## Use case specifications

Use-case implementations are separate from the reusable `mlkit` application
package. The core package owns the `UseCase` base contract and
[entry-point registry](src/mlkit/use_cases/registry.py), while the included
implementations live in the dedicated
[use_cases module](use_cases/src/use_cases). Each use case defines its
`target_column`, `time_column`, `split_strategy` and `feature_schema`, as
well as optional feature-engineering (`feature_builder_factory`),
`index_column` and optional `metadata_fields`, which map additional retained
column names to Pydantic-compatible types. Shared training, batch prediction,
API, and monitoring code consumes this data contract.

The `mlkit-use-cases` workspace package exposes churn, diabetes, mushroom,
phishing and students use cases through `mlkit.use_cases` entry points.
`get_use_case()` discovers installed entry points and returns the named contract.
External use-case packages can use the same entry-point group without modifying
`mlkit`.

To add another use case:

1. Add a module under `use_cases/src/use_cases/<name>` with its Pydantic
   feature schema and feature-engineering transformer. Use the shared
   [identity feature transformer](src/mlkit/models/features.py) when no
   domain-specific feature engineering is required.
2. Construct a `UseCase` for the implementation and expose it from
   `use_cases/pyproject.toml` as an entry point in the `mlkit.use_cases`
   group. The entry-point value must resolve to the `UseCase` instance.
   Calls can also use `register_use_case()` for in-process registration.
3. Add an experiment YAML with the registered use case, split and model
   settings, and pass its path when invoking training.
4. Select the use case explicitly with `--use_case` for data preparation,
   batch prediction, monitoring, serving, and API log ingestion. Dataset and
   API log timestamps use the use case's time column, or `timestamp` when it is
   absent. Temporal use cases require a time column.

Training configurations are not substitutes for schema based input validation:
each use case owns its own data contract. Models need re-training after
changing use_case feature logic.

### Pydantic feature schema

A use-case-specific feature schema validates DataFrames at existing pipeline
boundaries and requests to the prediction API. Other optional columns (e.g.
target and time) are validated separately when present; use cases may declare
additional metadata fields such as IDs. Unknown DataFrame columns are
filtered, while recognized columns remain available. Pydantic coercion applies.
Direct calls to training, tuning, and predictor methods expect validated input.

### Data contract for churn use case

Training and inference data use the following customer features:

| Field | Type and constraints |
| --- | --- |
| `age` | Integer from 18 to 115 |
| `tenure` | Non-negative integer |
| `usage_frequency` | Non-negative integer |
| `support_calls` | Non-negative integer |
| `payment_delay` | Non-negative integer |
| `last_interaction` | Non-negative integer |
| `total_spend` | Non-negative number |
| `gender` | `Female` or `Male` |
| `subscription_type` | `Basic`, `Standard`, or `Premium` |
| `contract_length` | `Monthly`, `Quarterly`, or `Annual` |

For this churn use case, training data also requires a binary `churn` target
(`0` or `1`). Depending on the workflow, data may also contain `customer_id`
and `reference_date`. CSV loading normalizes column names; `customer_id` can be
selected as the CSV index.

The churn data contract is validated with Pydantic; see the
[churn feature schema](use_cases/src/use_cases/churn/schema.py).


## Model configuration and tracking reference

### Configuration and classifiers

Experiment configurations live under `pipeline/<use_case>/params.yaml` and
are shared by DVC and training. They separate model parameters, preprocessing,
tuning, calibration, registration, promotion and monitoring settings.
Threshold selection is determined by the use-case contract.

The model catalog currently supports:

| Alias | Estimator |
| --- | --- |
| `dc` | `DummyClassifier` |
| `nb` | `GaussianNB` |
| `lr` | `LogisticRegression` |
| `lda` | `LinearDiscriminantAnalysis` |
| `qda` | `QuadraticDiscriminantAnalysis` |
| `knn` | `KNeighborsClassifier` |
| `lsvc` | `LinearSVC` |
| `svc` | RBF `SVC` |
| `dt` | `DecisionTreeClassifier` |
| `ada` | `AdaBoostClassifier` |
| `et` | `ExtraTreesClassifier` |
| `rf` | `RandomForestClassifier` |
| `hgb` | `HistGradientBoostingClassifier` |

Classifier implementations and tuning search spaces are defined in the
[model catalog](src/mlkit/models/catalog.py). The feature pipeline adds
custom feature engineering before preprocessing and classification.

Example training configuration:

```yaml
use_case: churn
split:
  name: temporal-70-10-10-10
random_state: 26

model:
  classifier: dc
  classifier_params: {}

preprocessing:
  numeric_impute_strategy: median
  categorical_impute_strategy: most_frequent

tuning:
  enabled: false
  n_trials: 64
  n_splits: 4
  metric: roc_auc

feature_selection:
  enabled: false
  threshold: 0.0
  n_repeats: 5

shap:
  max_background: 25
  max_samples: 25
  max_display: 10

calibration:
  method: none
  n_splits: 3
  n_bins: 10

promotion:
  enabled: false
  min_delta: 0.005
  metric_weights:
    roc_auc: 0.2
    pr_auc: 0.2
    f1: 0.2
    brier_score: 0.2
    calibration_error: 0.2
registration:
  enabled: false
```

The configured use-case contract supplies the target, time, and feature columns.

The training config's `random_state` is the fallback root seed for standalone
training. The training CLI accepts `--random_state`; Python callers can pass
`random_state=` to `run_training_job`. Either overrides the config root.
Optional `seeds.training` and `seeds.classifier` integers in
the training config override that root for the respective components. The CLI
options `--training_random_state` and `--classifier_random_state` (or Python
arguments with the same names) override those component settings. Omitted
values leave config overrides in place; explicit CLI `inherit` clears the
component override. Configure classifier
randomness through this mechanism, not `model.classifier_params.random_state`.
Standalone split, synthetic-date preparation, and monitoring commands accept
`--random_state` and their respective `--split_random_state`,
`--preparation_random_state`, and `--monitoring_random_state` override options.
Seeds must be integers from 0 to 4294967295.

MLflow logs the root and effective training and applicable classifier seeds;
the actual random split seed remains in split metadata. MLflow logs both the
original file and `config/resolved_training.json`, including effective options,
seeds, model parameters and, when tuning, the search space. Seeds alone do not
ensure identical results across environments;
parallel Optuna trials can also be nondeterministic.

`--n_jobs` overrides the total CPU job budget for a run. The library default is
`1`; it accepts positive integers, and uses `-1` to request all available CPUs.
During tuning, trials run in parallel while individual estimators use one job;
during calibration, folds run in parallel while inner estimators use one job.
For uncalibrated fitting, the classifier uses the budget if it supports
`n_jobs`.

### Calibration

Calibration is selected by `calibration.method`, optionally overridden per run
with `--calibration_method`: `none`, `sigmoid` (Platt scaling), or `isotonic`.
The library default is `none`. The training
config YAML sets the number of folds and bins used for calibration. For
calibrated runs of temporal use-cases, `CalibratedClassifierCV` uses expanding
historical folds: each calibration fold is later than the fold's model-fitting
data. Non-temporal use-cases use stratified random folds. To compare
calibration approaches, run separate experiments with the same data and
classifier while changing `--calibration_method`.

`LinearSVC` and `SVC` require `--calibration_method` to be `sigmoid` or
`isotonic`.
They do not provide probabilities when used without calibration. During Optuna
ranking-metric evaluation, these estimators are scored using their decision
function.

### Class selection

The use case determines class selection automatically. For binary targets,
`max_f1` selects an F1-maximizing probability threshold on the independent
validation cohort. For multiclass targets, `argmax` selects the class with the
highest probability and no threshold is used. Tuning, calibration and final
fitting use only the fit cohort; the separate test set is used only for
evaluation.

Runs record `class_selection_strategy` in MLflow and
`training.class_selection_strategy` in the training manifest. Binary runs
also log the threshold. The reliability diagram is logged under `calibration/`.
Its points show mean predicted probability and observed positive fraction; point
area and the count stems below the plot show how many samples support each bin.
Multiclass plots show one-vs-rest curves and a separate count row per class.
Training uses equal-width (uniform) bins, as does expected calibration error
(ECE).

### Evaluation

After completing hyperparameter tuning (optional), probability calibration and
threshold selection, evaluation metrics like ROC AUC, PR AUC, accuracy,
precision, recall, F1, Brier score, expected calibration error (ECE), fit time,
and prediction time are computed and recorded.

### Registry and promotion

Registration and promotion are selected in the experiment configuration and
can be overridden with `--register-model` and `--promote-model`. The library
defaults are disabled. A run registers an immutable model version when
registration is enabled.

Champion promotion compares the weighted score configured in
`promotion.metric_weights`: ROC AUC, PR AUC, and F1 contribute positively,
while Brier score and ECE are inverted so lower values improve the score.
The model name is `{use_case}-model`, so each use case has its own registered
model and champion lifecycle. The candidate must exceed the champion's score by
`promotion.min_delta`.

Champions from older runs that lack any configured metric are not comparable
and are not automatically replaced; retrain the baseline with calibration
evaluation before enabling automated promotion. The prior champion is retained
under `former_champion`.

Use `--register-model false` or `--no-register-model` to disable registration;
the bare `--register-model` flag enables it. Promotion remains separately
controlled with `--promote-model` / `--no-promote-model`.

### Manifests and model cards

Training writes a compact manifest identifying the MLflow run, use case, exact
logged model URI and ID, optional registered model version, target classes,
class-selection strategy and threshold. Use it for reproducible batch scoring
or serving instead of relying on a mutable alias.

Serving checks the logged model and run identities and prediction contract
against MLflow. It also validates the manifest's use case against the selected
`USE_CASE`. For a registered model it also checks the selected version.
Monitoring requires a registered version.

MLflow is the authoritative training record, including resolved configuration,
split and feature metadata, metrics and lifecycle decisions. Every successful
training run includes a Markdown model card derived from those facts, even when
registration and manifest writing are disabled. For more details see the
[tracking submodule](src/mlkit/tracking).

Training finalizes the MLflow run before atomically publishing the local
manifest. Registry registration and promotion are not transactional with run
logging: if a later step fails, the run fails and the error log reports any
completed registration and possible alias changes. Existing registry changes
are not automatically rolled back.

### MLflow logged artifacts and run metadata

MLflow run metadata (metrics, parameters, and tags) is separate from files and
models logged to the run. Training runs log evaluation metrics and training
parameters such as classifier, feature, calibration, threshold, registration
and promotion settings.
They also include tags for calibration, threshold-data source, and feature
count. Logged files and models include:

| Training artifact | MLflow location or details |
| --- | --- |
| Fitted scikit-learn pipeline | Logged model named `model`; the manifest records its logged-model URI |
| Original and resolved training configuration | `config/` and `config/resolved_training.json` |
| Reliability diagram | `calibration/reliability_diagram.png` |
| SHAP beeswarms | `shap/class_<label>_model.png` or `shap/class_<label>_fold_<index>.png` |
| Feature selection details | `feature_selection/importances.json` when enabled |
| Training manifest JSON | `manifest/` when manifest writing is enabled (enabled by default) |
| Model card and source facts | `documentation/model_card.md` and `documentation/training_facts.json` |

When `monitor` is run with `--mlflow_experiment_name` or `--run_name` (as in the
DVC monitoring pipeline), it logs the summary CSV under `monitoring/` and adds
tags describing its input cohorts and, when available, the model. The command
also writes its report under the default use-case monitoring directory or the
explicit `--output_dir`.

The DVC pipeline for reproducible training experiments writes separate
manifests and predictions under `data/<use_case>/manifests` and
`data/<use_case>/predictions`. The local manifests can be used for scoring and
serving. As indicated above, each manifest is also logged along with its MLflow
run.

To browse run metadata and artifacts, start the MLflow UI using the tracking
database path configured for this project (replace it if `TRACKING_DIR` or
`MLFLOW_TRACKING_URI` is overridden), then open the run's **Artifacts** view:

```bash
uv run mlflow ui --backend-store-uri sqlite:///tracking_local/mlflow.db
```

The UI is available at <http://127.0.0.1:5000> by default. To list files
directly from a run instead, set the tracking URI to the project's database:

```bash
MLFLOW_TRACKING_URI=sqlite:///tracking_local/mlflow.db \
  uv run mlflow artifacts list --run-id RUN_ID
```

The tracking database and artifact files are separate local state. Preserve or
share both the database in `TRACKING_DIR` and files in `ARTIFACT_DIR` to retain
run metadata and artifacts across machines; sharing only one does not provide
a complete MLflow history.

## Runtime configuration

Environment variables can override the runtime defaults. Settings are read once
per workflow or API process and are immutable snapshots; change the environment
before starting a workflow or construct a new settings instance.

| Variable | Local default | Purpose |
| --- | --- | --- |
| `USE_CASE` | Required for serving | Registered use_case contract selected by the API |
| `MLFLOW_TRACKING_URI` | SQLite at `tracking_local/mlflow.db` | MLflow tracking and registry |
| `MLFLOW_EXPERIMENT_NAME` | `test` | Default monitoring experiment |
| `MODEL_NAME` | Unset | Registered model name for serving (required unless using a manifest) |
| `MODEL_ALIAS` | `champion` | Alias used to load a serving model |
| `MODEL_VERSION` | Unset | Optional exact model version |
| `MODEL_MANIFEST` | Unset | Optional manifest selecting a logged model |
| `API_HOST` | `127.0.0.1` | Host interface for `serve` |
| `API_PORT` | `8000` | Port for `serve` |
| `REQUEST_ID_HEADER` | `X-Request-ID` | Header used to pass request IDs |
| `LOG_FEATURES` | `False` | Set to `True` to include validated features in API logs |
| `LOG_LEVEL` | Application default | Logging verbosity |

Runtime directories can also be overridden:

| Variable | Local default relative to project root | Container default |
| --- | --- | --- |
| `MLKIT_PROJECT_ROOT` | Current working directory | `/app` |
| `DATA_DIR` | `data` | `/app/data` |
| `ARTIFACT_DIR` | `artifacts_local` | `/app/artifacts` |
| `TRACKING_DIR` | `tracking_local` | `/app/tracking` |
| `LOGGING_DIR` | `logs_local` | `/app/logs` |

`MLKIT_PROJECT_ROOT` defaults to the current working directory. Each
individual directory variable overrides its root-derived default; relative
directory paths are resolved against the current working directory.
Training accepts an explicit experiment file path, including a file outside
the repository. Serving does not require this file.

Explicit function arguments take precedence over settings and environment
variables. When constructing settings directly, use Python field names such as
`RuntimeSettings(data_dir=...)`.

Settings are immutable: construct a new instance with the desired values
instead of changing fields after creation.

If `MLFLOW_TRACKING_URI` is unset, the SQLite database is located inside the
effective `TRACKING_DIR`. Docker and Compose explicitly set the URI; override
both settings together to change the MLflow tracking location.

## Run with Docker Compose

The Compose service builds the API image and mounts data, registry state,
artifacts, logs, and outputs from the repository. It mounts `pipeline/`
read-only. Docker Engine and the Compose plugin are required.

```bash
cp .env.example .env
# Set USE_CASE in .env
docker compose up --build -d
docker compose ps
curl http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/ready
```

The process can start without a registered model: `/health` returns `200`,
while `/ready` and `/predict` return `503` until the configured model can be
loaded. Because the Compose health check uses `/ready`, the container remains
unhealthy until a model is available. After preparing input data and train/test
splits under the mounted `data/` directory, train a model in the same Compose
environment with:

```bash
docker compose run --rm -e DATA_DIR=/app/data/churn api train \
  --config pipeline/churn/params.yaml --no-register-model
```

Other CLI commands are available by overriding the default `serve` command,
for example:

```bash
docker compose run --rm api batch-predict \
  --use_case churn \
  --input_dataset partitioned \
  --start_date 2026-01-01 \
  --end_date 2026-06-30
```

Stop the service with `docker compose down`. The mounted host directories
remain in place.

## Development

Run tests and Ruff checks:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The default environment includes the bundled use cases. To run only the core
tests without installing them:

```bash
uv run --isolated --no-group use-cases pytest tests
```

The `use-cases` group remains enabled with `--no-dev`; exclude it explicitly when
it is not needed.

Install the repository's pre-commit hooks with `uv run pre-commit install`.
CI installs locked dependencies, runs Ruff lint and format checks, and runs
the full test suite with at least 90% statement coverage for `src/mlkit`.
Tests generate their own temporary data and isolated MLflow state.

## License compliance

The project is licensed under MIT; see [LICENSE](LICENSE).

Generate a machine-readable report of installed packages and check it against
[license-policy.json](license-policy.json):

```bash
uv sync --all-groups
uv run pip-licenses --format=json --output-file=license-report.json
uv run python scripts/check_licenses.py license-report.json
```

GPL-licensed packages are reported but do not fail the check. AGPL and SSPL
are rejected, as are proprietary license labels unless the exact package and
reported label have a documented exception. Missing or newly unrecognized
license labels also require review. Exceptions are kept package-specific and
include a reason based on the package's license terms; packages are not
approved solely because they are transitive.

CI runs the same check across all dependency groups and uploads
`license-report.json` as the `dependency-license-report` artifact.
Pull requests also run GitHub Dependency Review against the SPDX
allow-list and package exceptions in
[.github/dependency-review-config.yml](.github/dependency-review-config.yml);
enable the repository's dependency graph for the action to evaluate pull
requests.

## Repository layout

```text
src/mlkit/             Application package
  config/              Runtime and training configuration
  data/                Loading, validation, partitioning, and splitting
  evaluation/          Model metrics
  models/              Feature engineering and classifier catalog
  use_cases/           UseCase contracts and entry-point registry
  monitoring/          Performance, drift, and operational reports
  serving/             FastAPI service and inference logging
  tracking/            MLflow integration, registry, and manifests
  training/            Training and hyperparameter tuning
use_cases/             Separate use-case workspace package
  src/use_cases/       Churn, diabetes, mushroom, phishing, and other use-case implementations
  tests/               Use-case implementation tests
data/<use_case>/       Per-use-case local data (not stored in Git)
  manifests/           Training manifests
  partitioned/         Month-partitioned Parquet data
  predictions/         Batch prediction datasets
  raw/                 Local input CSVs
  splits/              Train/test Parquet files
tests/                 Unit and integration tests
compose.yaml           Local container stack
pipeline/<use_case>/   DVC orchestration for different use-cases
  dvc.yaml             Data preparation, training, and scoring pipeline
  monitoring/dvc.yaml  Monitoring pipeline
  params.yaml          Use-case experiment parameters
```

## Scope and limitations

This repository is a local-first MLOps example. It does not include a shared
MLflow service or artifact store, cloud or Kubernetes deployment configuration,
automated production CD, authentication or authorization, CORS configuration,
or automatically generate data and HTTP schemas from training configuration.
