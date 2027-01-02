"""Serve sample records through the prediction API."""

from __future__ import annotations

import argparse
import logging
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from mlkit.cli import _parse_port
from mlkit.config import ServingSettings, configure_logging
from mlkit.config.seeds import parse_seed, parse_seed_override, resolve_seed
from mlkit.data.ingestion import load_raw_data, normalize_strings
from mlkit.data.validation import validate_data
from mlkit.use_cases import UseCase, get_use_case

API_STARTUP_TIMEOUT_SECONDS = 30
API_HEALTH_CHECK_INTERVAL_SECONDS = 1


def load_sample_data(
    use_case: UseCase,
    settings: ServingSettings,
    input_csv: str | None = None,
    input_parquet: str | None = None,
    sample_size: int = 100,
    random_state: int = 42,
    drop_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load, validate, and sample inference data.

    Reads the inference dataset, validates its contents against the
    inference schema, and returns a random sample of records.

    Args:
        use_case: Explicit data contract for the sample features.
        settings: Runtime configuration containing data locations.
        input_csv: Name of the CSV file in the raw data directory, if used.
        input_parquet: Parquet file path relative to the data directory, if used.
        sample_size: Number of records to sample.
        random_state: Seed used for reproducible sampling.
        drop_columns: Optional list of column names to drop from loaded data.

    Returns:
        A validated DataFrame containing the sampled inference records.
    """

    if input_csv is not None and input_parquet is None:
        df = load_raw_data(
            file_name=input_csv,
            index_col=use_case.index_column,
            data_dir=settings.data_dir / "raw",
            drop_columns=drop_columns,
        )
    elif input_parquet is not None and input_csv is None:
        df = pd.read_parquet(settings.data_dir / input_parquet)
        df.columns = normalize_strings(df.columns)
        df = df.convert_dtypes()
        if drop_columns:
            df = df.drop(columns=normalize_strings(drop_columns), errors="ignore")
        if use_case.index_column:
            df = df.set_index(use_case.index_column)
        df = df.dropna(how="all")
    else:
        raise ValueError("Provide exactly one of input_csv or input_parquet.")

    df = validate_data(df=df, use_case=use_case)

    return df.sample(
        n=sample_size,
        random_state=random_state,
    )


def predict_samples(
    use_case: UseCase,
    df: pd.DataFrame,
    settings: ServingSettings,
    timestamp: datetime | None = None,
) -> pd.DataFrame:
    """Generate predictions for a collection of samples.

    Sends each row of the provided DataFrame to the prediction API and
    combines the returned prediction results with the original input
    features.

    Args:
        use_case: Explicit data contract for the sample features.
        df: DataFrame containing inference records.
        settings: Runtime configuration containing API connection
            details.
        timestamp: Optional timestamp to use for all prediction requests. If
            not provided, the use-case event time column in `df` is used when present.

    Returns:
        A DataFrame containing the original input features and API prediction
        results, with one probability column per class.

    Raises:
        requests.HTTPError: If any prediction request returns a non-
            successful status code.
        ValueError: If the API port is zero and cannot be connected to.
    """
    if settings.api_port == 0:
        raise ValueError("A sample client requires a nonzero API port.")
    logger = logging.getLogger(__name__)

    predictions = []

    url = f"http://{settings.api_host}:{settings.api_port}/predict"
    for index, (_, row) in enumerate(df.iterrows(), start=1):
        if index % 100 == 0:
            logger.info("Processed %s/%s samples", index, len(df))
        features = row.to_dict()
        row_timestamp = features.pop(use_case.event_time_column, None)

        effective_timestamp = timestamp if timestamp is not None else row_timestamp

        params = (
            {"timestamp": pd.Timestamp(effective_timestamp).isoformat()}
            if pd.notna(effective_timestamp)
            else {}
        )

        features = {
            name: None if pd.isna(value) else value for name, value in features.items()
        }
        response = requests.post(url=url, json=features, params=params)
        response.raise_for_status()
        predictions.append(response.json())

    results = pd.DataFrame(predictions, index=df.index)
    probabilities = pd.DataFrame(index=df.index)
    if use_case.task == "classification":
        probabilities = pd.json_normalize(results.pop("predicted_probabilities"))
        probabilities.columns = [
            f"predicted_probability_{label}" for label in probabilities.columns
        ]
    metadata = pd.json_normalize(results.pop("metadata"))
    metadata.index = df.index
    return pd.concat(
        [
            df.drop(columns=[use_case.event_time_column], errors="ignore"),
            results,
            probabilities,
            metadata,
        ],
        axis=1,
    )


def save_predictions(
    df: pd.DataFrame,
    run_id: str,
    settings: ServingSettings,
) -> Path:
    """Persist prediction results to a CSV file.

    Writes the DataFrame under the `sample_predictions` directory using
    the naming convention ``{run_id}_sample_predictions.csv``.

    Args:
        df: DataFrame containing prediction results.
        run_id: Identifier used as the filename prefix.
        settings: Runtime configuration containing the data directory.

    Returns:
        Path to the generated CSV file.
    """

    output_path = (
        settings.data_dir / "sample_predictions" / f"{run_id}_sample_predictions.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.reset_index(drop=True).to_csv(
        output_path,
        index=False,
    )

    return output_path


def serve_samples(
    use_case: UseCase,
    input_csv: str | None,
    input_parquet: str | None,
    *,
    sample_size: int,
    random_state: int,
    settings: ServingSettings | None = None,
    timestamp: datetime | None = None,
    drop_columns: list[str] | None = None,
) -> Path:
    """Generate and store predictions for sampled inference data.

    Loads and validates inference data, draws a random sample of records,
    submits the records to the prediction API, and stores the resulting
    predictions in a CSV file.

    Args:
        use_case: Explicit data contract used for loading and inference.
        input_csv: Name of the CSV file in the raw data directory, if used.
        input_parquet: Parquet file path relative to the data directory, if used.
        sample_size: Number of records to sample and score.
        random_state: Seed used for reproducible sampling and run
            identification.
        settings: Runtime configuration. If not provided, a default
            configuration is created.
        timestamp: Optional timestamp for the sampled data.
        drop_columns: Optional list of column names to drop from loaded
            data.

    Returns:
        Path to the generated prediction CSV file.

    Raises:
        requests.HTTPError: If any prediction request returns a non-
            successful status code.
    """

    settings = settings or ServingSettings()

    df_sample = load_sample_data(
        use_case=use_case,
        settings=settings,
        input_csv=input_csv,
        input_parquet=input_parquet,
        sample_size=sample_size,
        random_state=random_state,
        drop_columns=drop_columns,
    )

    df_predictions = predict_samples(
        use_case=use_case,
        df=df_sample,
        settings=settings,
        timestamp=timestamp,
    )

    run_id = f"{random_state:04d}"

    return save_predictions(
        df=df_predictions,
        run_id=run_id,
        settings=settings,
    )


def start_api_server(host: str, port: int) -> subprocess.Popen:
    """Start the FastAPI server in a subprocess.

    Args:
        host: Interface on which the server listens.
        port: TCP port on which the server listens.

    Returns:
        Handle to the server subprocess.
    """
    return subprocess.Popen(
        [
            "uv",
            "run",
            "uvicorn",
            "mlkit.serving.api:create_app_from_environment",
            "--host",
            host,
            "--port",
            str(port),
            "--no-access-log",
            "--factory",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
    )


def wait_for_api(
    host: str,
    port: int,
    timeout_seconds: int = API_STARTUP_TIMEOUT_SECONDS,
) -> None:
    """Wait until the API responds successfully.

    Args:
        host: API hostname.
        port: API port.
        timeout_seconds: Maximum time to wait for a healthy response.

    Raises:
        TimeoutError: If the health endpoint does not respond in time.
    """

    health_url = f"http://{host}:{port}/health"

    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        try:
            response = requests.get(
                health_url,
                timeout=2,
            )

            if response.status_code == 200:
                return

        except requests.RequestException:
            pass

        time.sleep(API_HEALTH_CHECK_INTERVAL_SECONDS)

    raise TimeoutError(f"API did not become ready within {timeout_seconds} seconds.")


def stop_api_server(process: subprocess.Popen) -> None:
    """Stop the API subprocess.

    Args:
        process: Server subprocess to terminate.
    """

    process.terminate()

    try:
        process.wait(timeout=10)

    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def custom_parser(settings: ServingSettings | None = None) -> argparse.ArgumentParser:
    """Build the command-line parser for sample serving.

    Args:
        settings: Optional serving settings used for parser defaults.

    Returns:
        Configured argument parser.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--use_case",
        default=os.environ.get("USE_CASE"),
        help="Registered use-case name (or set USE_CASE).",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Registered model name (defaults to the configured serving model).",
    )
    parser.add_argument(
        "--model_version",
        type=int,
        default=None,
        help="Exact registered model version; mutually exclusive with a manifest.",
    )
    parser.add_argument(
        "--model_manifest",
        type=Path,
        default=None,
        help="Path of model manifest in configured data directory.",
    )
    sample_input = parser.add_mutually_exclusive_group(required=True)
    sample_input.add_argument(
        "--input_csv",
        type=str,
        help="Name of the CSV file in the raw data directory to sample from.",
    )
    sample_input.add_argument(
        "--input_parquet",
        type=str,
        help="Parquet file relative to the data directory to sample from.",
    )
    parser.add_argument(
        "--sample_size",
        default=1000,
        type=int,
        help="Number of sample to be drawn randomly and served to API.",
    )
    parser.add_argument(
        "--random_state",
        required=False,
        type=parse_seed,
        help="Random seed to allow reproducible sample draws.",
    )
    parser.add_argument(
        "--monitoring_random_state",
        type=parse_seed_override,
        help="Sample seed override, or 'inherit' to use the root seed.",
    )
    parser.add_argument(
        "--timestamp",
        type=datetime.fromisoformat,
        help="ISO-8601 timestamp, e.g. '2026-09-30T12:00:00'",
    )
    parser.add_argument(
        "--drop_columns",
        nargs="*",
        default=[],
        help="Columns to remove before sending records to the API",
    )
    parser.add_argument(
        "--host",
        default=settings.api_host if settings is not None else None,
        help="Hostname for the API server.",
    )
    parser.add_argument(
        "--port",
        type=_parse_port,
        default=settings.api_port if settings is not None else None,
        help="Port for the API server.",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for local development.",
    )

    return parser


def configure_model_environment(
    *,
    args: argparse.Namespace,
    settings: ServingSettings | None = None,
) -> None:
    """Configure model-related environment variables.

    Args:
        args: Parsed command-line arguments selecting the model or manifest.
        settings: Runtime settings used to resolve the manifest path.
    """

    if args.model_manifest is not None:
        settings = settings or ServingSettings()
        model_manifest_file = settings.data_dir / args.model_manifest
        os.environ["MODEL_MANIFEST"] = str(model_manifest_file)

    if args.model_name is not None and args.model_version is not None:
        os.environ.pop("MODEL_MANIFEST", None)
        os.environ["MODEL_NAME"] = args.model_name
        os.environ["MODEL_VERSION"] = str(args.model_version)


def main() -> None:
    """Generate predictions for a random sample of inference data.

    Reads inference data, validates it, samples a user-specified number
    of records, optionally removes selected columns, and sends each
    record to the prediction API. An optional timestamp can be
    provided for all prediction requests. The resulting predictions are
    combined with the sampled input data and written to a CSV file named
    with a four-digit run identifier. If no random state is provided, a
    random seed is generated.

    Raises:
        requests.HTTPError: If any prediction request returns a non-
            successful status code.
    """

    configure_logging()

    parser = custom_parser()
    args = parser.parse_args()

    if not args.use_case:
        parser.error("--use_case or USE_CASE is required.")
    if args.model_manifest is not None and (
        args.model_name is not None or args.model_version is not None
    ):
        parser.error(
            "--model_manifest cannot be combined with --model_name or --model_version."
        )
    if (args.model_name is None) != (args.model_version is None):
        parser.error("--model_name and --model_version must be provided together.")
    overrides: dict[str, str | int] = {}
    if args.host is not None:
        overrides["api_host"] = args.host
    if args.port is not None:
        overrides["api_port"] = args.port
    settings = ServingSettings(**overrides)
    args.host = settings.api_host
    args.port = settings.api_port
    if args.port == 0:
        parser.error("A sample client requires a nonzero API port.")

    configure_model_environment(args=args, settings=settings)
    os.environ["USE_CASE"] = args.use_case

    random_state = resolve_seed(
        args.random_state if args.random_state is not None else random.randint(1, 1000),
        args.monitoring_random_state,
    )

    api_process = start_api_server(
        host=args.host,
        port=args.port,
    )

    try:
        wait_for_api(
            host=args.host,
            port=args.port,
        )

        serve_samples(
            use_case=get_use_case(args.use_case),
            input_csv=args.input_csv,
            input_parquet=args.input_parquet,
            sample_size=args.sample_size,
            random_state=random_state,
            settings=settings,
            timestamp=args.timestamp,
            drop_columns=args.drop_columns,
        )

    finally:
        stop_api_server(api_process)


if __name__ == "__main__":
    main()
