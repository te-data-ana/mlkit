# Batch prediction, serving and deployment

[MLkit](../../../README.md) | [Training](../training/README.md) |
[Tracking](../tracking/README.md) | [Monitoring](../monitoring/README.md)

## Batch prediction

Forecasting uses a separate history-based batch workflow and model loader;
see the [forecasting guide](../../../docs/forecasting.md).

Batch prediction validates input and loads a model selected by
* a training manifest,
* an explicit registered name and version,
* or a configured model name and alias.

For example, after running the churn pipeline:

```bash
DATA_DIR=$PWD/data/churn \
uv run mlkit batch-predict \
  --use_case churn \
  --input_dataset splits/temporal-70-10-10-10_test.parquet \
  --output_dataset predictions/churn_example \
  --model_manifest manifests/churn-lr-temporal-70-10-10-10.json
```

Dataset paths are relative to `DATA_DIR`; CSV input is resolved under
`DATA_DIR/raw` and relative CSV output under `DATA_DIR/csv_predictions`.
Date bounds must be provided together or omitted together; a date-only end
includes the calendar day. Existing output partitions for result months are
replaced. For undated use cases, the default output is an unpartitioned dataset
directory. `--add_prediction_timestamp` can add a single UTC prediction
time when no event time exists.

Apart from
* input features,
* model version,
* and `predicted_value`,

**classification results** include
* class probabilities,
* binary threshold for binary classification,

**regression results** do not include probabilities or a threshold. Predictions
must be finite but are not constrained to the observed target domain.

A manifest cannot be combined with `--model_name` or `--model_version`.
Run `uv run mlkit batch-predict --help` for input and model options.

## HTTP API

After training, start the `FastAPI` service with an exact manifest:

```bash
DATA_DIR=$PWD/data/churn \
uv run mlkit serve \
  --use_case churn \
  --model_manifest manifests/churn-lr-temporal-70-10-10-10.json \
  --host 127.0.0.1 --port 8000
```

Alternatively, set `MODEL_NAME` and an alias or version for a registered
model. The model must match the selected use case.

The service loads the model once per process. `/health` is liveness; `/ready`
checks model readiness. If loading fails, the process remains live but
`/ready` and `/predict` return 503 until restarted with valid configuration.
API documentation is available at `http://127.0.0.1:8000/docs`.

For the churn contract, check readiness and send a prediction request:

```bash
curl http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/ready
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 42,
    "tenure": 18,
    "usage_frequency": 12,
    "support_calls": 2,
    "payment_delay": 0,
    "last_interaction": 7,
    "total_spend": 950.50,
    "gender": "Female",
    "subscription_type": "Standard",
    "contract_length": "Annual"
  }'
```

`POST /predict` accepts the selected use case feature schema and returns a
`predicted_value` for both tasks. Classification additionally returns a
`predicted_probabilities` mapping for every class; regression omits it.
Binary decisions use the trained threshold; multiclass decisions use the
highest probability. An optional `timestamp` query parameter overrides
inference time. Events use the use case's time column, or `timestamp` if it
has none. See the [use case contract](../../../use_cases/README.md) and
[monitoring guide](../monitoring/README.md) for logging and ingestion.

## Docker Compose

**Docker Engine** and the **Compose plugin** are required. Prepare a model
and ensure the configured container tracking and artifact locations contain
its state; the default Compose mounts are separate from the host defaults.
Compose mounts data, tracking state, artifacts, and logs; `pipeline/` is
read-only.

```bash
cp .env.example .env
# Configure USE_CASE and a model selector in .env.
docker compose up --build -d
docker compose ps
curl http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/ready
```

In general, the process can start without a registered model: `/health` returns
`200`, while `/ready` and `/predict` return `503` until the configured model
can be loaded. Because the Compose health check uses `/ready`, the container
remains unhealthy until a model is available.

After preparing input data under the mounted data directory, you can train a
model in the same Compose environment. Other CLI commands are available by
overriding the default `serve` command, for example:

```bash
docker compose run --rm -e DATA_DIR=/app/data/churn api train \
  --config pipeline/churn/params.yaml --no-register-model
```

```bash
docker compose run --rm -e DATA_DIR=/app/data/churn api batch-predict \
  --use_case churn \
  --input_dataset partitioned \
  --start_date 2026-01-01 \
  --end_date 2026-06-30
```

Stop the service with `docker compose down`. The mounted host directories
remain in place.

Note, that above Compose example provides an example environment, not a
complete production deployment.

## Runtime configuration

Settings are immutable snapshots read for a workflow or API process; change
the environment before starting it or construct new settings. Explicit
function arguments take precedence. Individual directory settings override
the root; relative paths resolve against the current working directory.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MLKIT_PROJECT_ROOT` | Current working directory | Root for default directories |
| `DATA_DIR` | `data` under project root | Inputs, splits and outputs |
| `ARTIFACT_DIR` | `artifacts_local` under project root | MLflow artifacts |
| `TRACKING_DIR` | `tracking_local` under project root | Default SQLite tracking database |
| `LOGGING_DIR` | `logs_local` under project root | Prediction and error JSONL logs |
| `MLFLOW_TRACKING_URI` | SQLite under `TRACKING_DIR` | Tracking and registry URI |
| `MLFLOW_EXPERIMENT_NAME` | `test` | Default monitoring experiment |
| `USE_CASE` | Required for serving | Serving use case contract |
| `MODEL_NAME` | Unset | Registered model name |
| `MODEL_ALIAS` | `champion` | Registry alias |
| `MODEL_VERSION` | Unset | Exact registered version |
| `MODEL_MANIFEST` | Unset | Training manifest model selector |
| `API_HOST`, `API_PORT` | `127.0.0.1`, `8000` | Serving address |
| `REQUEST_ID_HEADER` | `X-Request-ID` | Request ID header |
| `LOG_FEATURES` | `False` | Include validated input features in API logs |
| `LOG_LEVEL` | Application default | Logging verbosity |

Compose overrides directory and tracking defaults to container paths; see
[compose.yaml](../../../compose.yaml) and [.env.example](../../../.env.example).
When changing the Compose tracking location, coordinate the tracking URI,
directory mounts, and artifact paths.

## Potential path to production

The following is an **illustrative future architecture**, not functionality
provided by this repository:

```text
Versioned data + DVC remote ──> orchestrated training and quality gates
                                                  │
                                    shared MLflow + artifact storage
                                                  │
                                    approved immutable model version
                                                  │
                              container registry ──> managed serving runtime
                                                  │
                                telemetry ──> monitoring, alerts and review
```

1. **Share and protect state.**
    * Configure versioned data/snapshot storage and a `DVC` remote, a shared
    `MLflow` tracking/registry service, and durable artifact storage.
    * Design access control, retention, backups and recovery.
    * Verify backend compatibility and model/artifact access before migration.
2. **Automate and gate training.**
    * Run reproducible pipelines in an orchestrator.
    * Gate outputs on tests, data quality, model evaluation and appropriate
    human approval.
    * Track image, data and model provenance.
    * Define promotion and rollback policies rather than relying solely on
    a metric.
3. **Deploy securely.**
    * Build and publish versioned images to a container registry.
    * Deploy to a managed runtime or orchestrator.
    * Add TLS, authentication and authorization, network controls, secret
    management, resource limits and readiness-aware rollouts.
    * Pin an approved model version or manifest (aliases are mutable).
4. **Operate and govern.**
    * Centralize logs and metrics, define alerts and ownership, protect
    feature logs and apply retention rules.
    * Arrange reference data and delayed labels for drift and performance
    monitoring.
    * Investigate incidents, review models, and define retraining procedures.
5. **Adapt the boundaries.**
    * Validate concurrent access and remote storage.
    * Handle failed deployments and registry changes.
    * Test rollback and recovery.

Registry updates and run logging are not transactional; see
[tracking](../tracking/README.md). Production controls and infrastructure
above require implementation and operational design.
