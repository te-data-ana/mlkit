# MLkit

MLkit is a reusable toolkit for classification, regression and forecasting workflows.
As a portfolio project it demonstrates a practical approach to data science,
ML engineering and MLOps. It brings use-case-specific data contracts together
with shared tools for experimentation, model lifecycle management, inference
and monitoring.

## Contents

- [What MLkit demonstrates](#what-mlkit-demonstrates)
- [Architecture and ML lifecycle](#architecture-and-ml-lifecycle)
- [Quick start](#quick-start)
- [Use cases](#use-cases)
- [Workflows](#workflows)
- [Engineering practices](#engineering-practices)
- [Path to production](#path-to-production)
- [Repository guide](#repository-guide)
- [Scope and limitations](#scope-and-limitations)
- [License](#license)

## What MLkit demonstrates

- **Data science:** validated domain features, temporal or stratified dataset
  splits, classifier comparison, hyperparameter tuning, calibration,
  evaluation and feature explanations.
- **ML engineering:** reusable scikit-learn pipelines, typed use-case
  contracts, versioned model selection, batch prediction and a FastAPI
  inference service.
- **MLOps:** DVC pipelines, MLflow experiment tracking and model registry,
  model cards, monitoring reports, containerization and automated quality
  checks.

## Architecture and ML lifecycle

```text
Data acquisition ──> validation & cohorts ──> training & evaluation
                                                      │
                                        DVC pipelines + MLflow tracking
                                                      │
                                          model / manifest / registry
                                                      │
                                        batch prediction or HTTP serving
                                                      │
                                        data, model & service monitoring
```

The [core package](src/mlkit) provides shared workflows. The separate
[use-case package](use_cases/README.md) defines schemas and feature builders
for specific domains. DVC tracks pipeline dependencies and outputs; MLflow
records runs, artifacts and model lifecycle decisions.

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). From the
repository root:

```bash
uv sync --locked
uv run mlkit --help
```

For an end-to-end example, the phishing pipeline downloads a UCI dataset,
prepares cohorts, trains and registers a model, and scores the test cohort:

```bash
uv run dvc repro pipeline/phishing/dvc.yaml
```

This needs network access, disk space and potentially substantial compute:
the preset enables tuning and feature selection. It writes generated data
under `data/phishing/` and local MLflow tracking and artifacts at the project
root. See the [phishing guide](pipeline/phishing/README.md) for dataset
semantics, monitoring, outputs and limitations, and the
[pipeline guide](pipeline/README.md) for reproducibility.

## Use cases

| Use case | Task | What it illustrates |
| --- | --- | --- |
| [Bicycle rental](pipeline/bikerent/README.md) | Regression | Hourly rental count prediction and temporal monitoring |
| [Customer churn](pipeline/churn/README.md) | Binary classification | Temporal workflow with synthetic reference dates |
| [Concrete](pipeline/concrete/README.md) | Regression | Concrete strength prediction and regression monitoring |
| [Diabetes](pipeline/diabetes/README.md) | Binary classification | Health indicators and batch monitoring |
| [Bike demand](pipeline/b_demand/README.md) | Forecasting | Weekly hourly Seoul bike rental forecasts |
| [Energy](pipeline/energy/README.md) | Forecasting | Weekly industrial electricity consumption forecasts |
| [IoT network](pipeline/iot_network/README.md) | 12-class classification | Network traffic classification |
| [Mushroom](pipeline/mushroom/README.md) | Binary classification | Categorical and nullable features |
| [News popularity](pipeline/news_pop/README.md) | Regression | Online share-count prediction and batch monitoring |
| [Parkinson's telemonitoring](pipeline/parkinsons/README.md) | Regression | Subject-group splits for repeated health measurements |
| [Phishing](pipeline/phishing/README.md) | Binary classification | URL-feature classification |
| [Garment productivity](pipeline/productivity/README.md) | Regression | Team productivity prediction with temporal monitoring |
| [Students](pipeline/students/README.md) | 3-class classification | Academic outcome classification |
| [Power consumption](pipeline/power_cons/README.md) | Forecasting | Day-ahead forecasts for three power-consumption series |
| [Wine quality](pipeline/winequal/README.md) | Regression | Physicochemical features and rounded quality scores |

These are demonstrations, not decision systems. The case guides document
dataset attribution, privacy considerations and specific safety limitations.

## Workflows

| Goal | Entry point |
| --- | --- |
| Acquire, validate and split data | [Data preparation](src/mlkit/data/README.md) |
| Reproduce and compare experiments | [DVC pipelines](pipeline/README.md) |
| Build, tune and evaluate models | [Models](src/mlkit/models/README.md), [training](src/mlkit/training/README.md), [evaluation](src/mlkit/evaluation/README.md) |
| Forecast future series values | [Forecasting guide](docs/forecasting.md) |
| Track runs and manage models | [MLflow, manifests and registry](src/mlkit/tracking/README.md) |
| Generate predictions or serve an API | [Batch prediction and serving](src/mlkit/serving/README.md) |
| Examine model and service behavior | [Monitoring](src/mlkit/monitoring/README.md) |
| Extend MLkit to another domain | [Use-case contracts](use_cases/README.md) |

## Engineering practices

The uv workspace provides locked dependencies and separates reusable core
functionality from bundled use cases. Automated tests, Ruff, pre-commit hooks,
CI and dependency license checks support repeatable development. See the
[development guide](tests/README.md) for commands, coverage and CI details.

## Path to production

MLkit provides building blocks for an ML lifecycle, including a containerized
API and explicit model selection. A possible next step is to connect them to
shared data and model stores, automated training and approval gates, secure
managed serving, and centralized observability.

This is a **potential architecture**, not a claim that those production
services are implemented. The [production-path guide](src/mlkit/serving/README.md#potential-path-to-production)
describes the transition, security controls, operational responsibilities
and limitations in more detail.

## Repository guide

| Location | Contents |
| --- | --- |
| [src/mlkit/](src/mlkit) | Reusable data, modeling, training, tracking, serving and monitoring code |
| [cli.py](src/mlkit/cli.py) | Argument parsing and command dispatch behind the `mlkit` console command and `mlkit.cli.main(argv)` |
| [use_cases/](use_cases/README.md) | Workspace package with domain contracts and features |
| [pipeline/](pipeline/README.md) | Case-specific DVC pipelines and configurations |
| [data/](data) | Use-case data locations and selected data-layout guides |
| [tests/](tests/README.md) | Core and use-case testing and development guidance |
| [compose.yaml](compose.yaml) | Containerized API example |

## Scope and limitations

The current workflows use local data, tracking state and artifacts by
default. A shared MLflow service or artifact store, cloud or Kubernetes
deployment, automated production CD, authentication and authorization, and
CORS configuration are not included. Dataset and model suitability, data
protection, and production operations remain the responsibility of the
operator. Simulated timestamps and monitoring traffic do not demonstrate
real-world production performance.

## License

MLkit is distributed under the [MIT license](LICENSE). Dataset and dependency
licenses have their own terms; see the case guides and
[license-compliance instructions](tests/README.md#license-compliance).
