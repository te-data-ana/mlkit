# Reproducible ML pipelines

[MLkit](../README.md) | [Data](../src/mlkit/data/README.md) |
[Training](../src/mlkit/training/README.md) |
[Monitoring](../src/mlkit/monitoring/README.md)

Each use case has a `params.yaml` and a `DVC` training pipeline. Tabular use
cases also have a separate monitoring pipeline. From the repository root, an
explicit path selects the use case and its parameters:

```bash
uv run dvc repro pipeline/<use_case>/dvc.yaml
uv run dvc repro pipeline/<use_case>/monitoring/dvc.yaml
uv run dvc status
```

The UCI-backed pipelines fetch a snapshot, prepare and split data, train, and
score a held-out cohort. Churn instead requires supplied CSVs. Monitoring is
a separate workflow using either scored batch data or simulated API traffic.
See the case guides for prerequisites, outputs, dataset attribution, and
limitations. Network access, disk space and potentially substantial compute
are required to execute training; the `datasets` extra is installed by the
pipeline command when needed.

## Use cases

| Case | Task | Data and split | Directory | Parameters | Training | Monitoring |
| --- | --- | --- | --- | --- | --- | --- |
| [Bike demand](b_demand/README.md) | Forecasting hourly rentals | UCI 560, rolling windows | [`b_demand/`](b_demand/) | [`params.yaml`](b_demand/params.yaml) | [`dvc.yaml`](b_demand/dvc.yaml) | Not available |
| [Bikerent](bikerent/README.md) | Regression hourly rentals | UCI 275, temporal | [`bikerent/`](bikerent/) | [`params.yaml`](bikerent/params.yaml) | [`dvc.yaml`](bikerent/dvc.yaml) | [`monitoring/dvc.yaml`](bikerent/monitoring/dvc.yaml) |
| [Churn](churn/README.md) | Binary customer churn | Supplied CSVs, synthetic dates, temporal | [`churn/`](churn/) | [`params.yaml`](churn/params.yaml) | [`dvc.yaml`](churn/dvc.yaml) | [`monitoring/dvc.yaml`](churn/monitoring/dvc.yaml) |
| [Concrete](concrete/README.md) | Regression strength | UCI 165, random | [`concrete/`](concrete/) | [`params.yaml`](concrete/params.yaml) | [`dvc.yaml`](concrete/dvc.yaml) | [`monitoring/dvc.yaml`](concrete/monitoring/dvc.yaml) |
| [Diabetes](diabetes/README.md) | Binary health indicator | UCI 891, stratified random | [`diabetes/`](diabetes/) | [`params.yaml`](diabetes/params.yaml) | [`dvc.yaml`](diabetes/dvc.yaml) | [`monitoring/dvc.yaml`](diabetes/monitoring/dvc.yaml) |
| [Energy](energy/README.md) | Forecasting | UCI 851, rolling windows | [`energy/`](energy/) | [`params.yaml`](energy/params.yaml) | [`dvc.yaml`](energy/dvc.yaml) | Not available |
| [IoT network](iot_network/README.md) | 12-class traffic | UCI 942, stratified random | [`iot_network/`](iot_network/) | [`params.yaml`](iot_network/params.yaml) | [`dvc.yaml`](iot_network/dvc.yaml) | [`monitoring/dvc.yaml`](iot_network/monitoring/dvc.yaml) |
| [Mushroom](mushroom/README.md) | Binary edibility label | UCI 848, stratified random | [`mushroom/`](mushroom/) | [`params.yaml`](mushroom/params.yaml) | [`dvc.yaml`](mushroom/dvc.yaml) | [`monitoring/dvc.yaml`](mushroom/monitoring/dvc.yaml) |
| [News popularity](news_pop/README.md) | Regression shares | UCI 332, random | [`news_pop/`](news_pop/) | [`params.yaml`](news_pop/params.yaml) | [`dvc.yaml`](news_pop/dvc.yaml) | [`monitoring/dvc.yaml`](news_pop/monitoring/dvc.yaml) |
| [Parkinson's](parkinsons/README.md) | Regression total UPDRS | UCI 189, subject-group random | [`parkinsons/`](parkinsons/) | [`params.yaml`](parkinsons/params.yaml) | [`dvc.yaml`](parkinsons/dvc.yaml) | [`monitoring/dvc.yaml`](parkinsons/monitoring/dvc.yaml) |
| [Phishing](phishing/README.md) | Binary URL classification | UCI 967, stratified random | [`phishing/`](phishing/) | [`params.yaml`](phishing/params.yaml) | [`dvc.yaml`](phishing/dvc.yaml) | [`monitoring/dvc.yaml`](phishing/monitoring/dvc.yaml) |
| [Power consumption](power_cons/README.md) | Forecasting | UCI 849, rolling windows | [`power_cons/`](power_cons/) | [`params.yaml`](power_cons/params.yaml) | [`dvc.yaml`](power_cons/dvc.yaml) | Not available |
| [Traffic](traffic/README.md) | Forecasting | UCI 492, rolling windows | [`traffic/`](traffic/) | [`params.yaml`](traffic/params.yaml) | [`dvc.yaml`](traffic/dvc.yaml) | Not available |
| [Productivity](productivity/README.md) | Regression team productivity | UCI 597, temporal | [`productivity/`](productivity/) | [`params.yaml`](productivity/params.yaml) | [`dvc.yaml`](productivity/dvc.yaml) | [`monitoring/dvc.yaml`](productivity/monitoring/dvc.yaml) |
| [Students](students/README.md) | Three-class academic outcome | UCI 697, stratified random | [`students/`](students/) | [`params.yaml`](students/params.yaml) | [`dvc.yaml`](students/dvc.yaml) | [`monitoring/dvc.yaml`](students/monitoring/dvc.yaml) |
| [Wine quality](winequal/README.md) | Regression quality score | UCI 186, random | [`winequal/`](winequal/) | [`params.yaml`](winequal/params.yaml) | [`dvc.yaml`](winequal/dvc.yaml) | [`monitoring/dvc.yaml`](winequal/monitoring/dvc.yaml) |

## Configuration and experiments

For classification and regression, each `params.yaml` selects the use case,
split, model, preprocessing, tuning, feature selection, calibration,
registration, promotion, and monitoring. The current presets enable tuning and
model registration; promotion is disabled and feature selection enabled on use
case basis. See the selected configuration for actual values. These settings
may be expensive, and library defaults are not necessarily the same as the
presets.

The [forecasting configuration](power_cons/params.yaml) groups shared model,
training and registration settings similarly, with forecast-specific features
and minimum history instead of the tabular-only sections.

To excecute experiments with different parameters, preset parameters can be
replaced. For example, vary the root seed while retaining the phishing split
seed:

```bash
uv run dvc exp run --name phishing-new-seed \
  --set-param pipeline/phishing/params.yaml:random_state=123 \
  --set-param pipeline/phishing/params.yaml:seeds.split=42 \
  pipeline/phishing/dvc.yaml
```

The root `random_state` and `seeds` overrides control preparation, splitting,
training, model and monitoring randomness where applicable. `inherit`
uses the root seed. Temporal splits and temporal cross-validation do not use
a split seed. See [training](../src/mlkit/training/README.md#seeds-and-parallelism)
for precedence and reproducibility limits.

Forecasting supports `seeds.training` and `seeds.model`. See the
[forecasting guide](../docs/forecasting.md).

Pipeline and parameter files are added to Git so DVC can include them in
its experiment workspace. To run another named **DVC experiment**, for
instance to tune another model with enabled registration, execute:

```bash
uv run dvc exp run pipeline/<use_case>/dvc.yaml \
  --name <use_case>-hgb-reg \
  --set-param pipeline/<use_case>/params.yaml:model.model_alias=hgb \
  --set-param pipeline/<use_case>/params.yaml:tuning.enabled=true \
  --set-param pipeline/<use_case>/params.yaml:registration.enabled=true
```

## Data and reproducibility

`DVC` tracks stage dependencies and outputs; `MLflow` records experiments,
models, metrics and lifecycle decisions. Pipeline manifests and predictions
are persistent outputs, but repeating the same case/model/split
combination reuses its output paths rather than creating a separate archive.
Record and preserve the `dvc.lock` and cache as well as `MLflow` tracking metadata
and artifacts when reproducing a run elsewhere. Check `uv run dvc status` before
reproduction, particularly when runs are expensive.

The repository does not configure a `DVC` remote. Churn CSV contents are not
committed; its tracked `.dvc` pointers alone cannot supply them via
`dvc pull`. Supply the inputs yourself or configure suitable shared storage.
UCI pipelines download data and save a local snapshot, but `DVC` cannot detect
upstream changes automatically. To deliberately refresh a snapshot and then
reproduce downstream stages, for example:

```bash
uv run dvc repro --force pipeline/phishing/dvc.yaml:fetch_and_prepare_uci
uv run dvc repro pipeline/phishing/dvc.yaml
```

A later download is not guaranteed to match an older snapshot. Dataset
licenses, privacy constraints and usage warnings apply independently of
whether data is technically accessible. See
[data preparation](../src/mlkit/data/README.md) and
[MLflow tracking](../src/mlkit/tracking/README.md).
