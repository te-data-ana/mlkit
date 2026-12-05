# IoT network traffic pipeline

[MLkit](../../README.md) | [All pipelines](../README.md) |
[Use-case implementation](../../use_cases/src/use_cases/iot_network) |
[Parameters](params.yaml) | [Data layout](../../data/iot_network/README.md)

This workflow uses UCI RT-IoT2022 dataset 942 to classify 12 network
traffic types, including attacks and normal traffic. The
[pipeline](dvc.yaml) defines the string-to-integer target mapping; the
use-case contract defines features, categorical columns and identifier
metadata. This demonstration is **not a production intrusion detection
system**.

## Reproduce

Install the workspace as described in the [quick start](../../README.md#quick-start).
Fetching UCI data needs network access; training may require substantial
compute and storage:

```bash
uv run dvc repro pipeline/iot_network/dvc.yaml
uv run dvc repro pipeline/iot_network/monitoring/dvc.yaml
```

The pipeline snapshots the dataset, makes stratified cohorts, trains and
registers a model, and scores the test cohort. The [preset](params.yaml)
enables tuning and feature selection with no calibration. Monitoring requires
a registered model and serves 800 monitoring records with a simulated
timestamp, then ingests API logs and compares them with test predictions.
It enables feature logging; use appropriate controls for network data.

See the [data layout](../../data/iot_network/README.md) and
[reproducibility guidance](../README.md#data-and-reproducibility). Simulated
timestamps and traffic do not establish production performance.

## Dataset attribution

B. S. and Rohini Nagapadma, *RT-IoT2022*,
[UCI Machine Learning Repository](https://doi.org/10.24432/C5P338).
Consult the [dataset page](https://archive.ics.uci.edu/dataset/942/rt-iot2022)
for current provenance and licensing terms before use.
