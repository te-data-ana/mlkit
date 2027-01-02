"""Command-line parsing and workflow dispatch for MLkit."""

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from .config import RuntimeSettings, ServingSettings, configure_logging
from .config.seeds import parse_seed, parse_seed_override, resolve_seed

# Keep the logger name used by the original package entry point.
logger = logging.getLogger("mlkit")


def _parse_boolean(value: str) -> bool:
    """Parse a boolean command-line value.

    Args:
        value: Case-insensitive boolean spelling or 0/1.

    Returns:
        The parsed boolean.

    Raises:
        argparse.ArgumentTypeError: If the value is not a recognized boolean.
    """
    normalized = value.lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, received '{value}'.")


def _parse_port(value: str) -> int:
    """Parse a TCP port in the range accepted by the server.

    Args:
        value: String representation of the port.

    Returns:
        The parsed port from 0 through 65535.

    Raises:
        argparse.ArgumentTypeError: If the value is not a valid port.
    """
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Port must be an integer.") from exc
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("Port must be between 0 and 65535.")
    return port


def main(argv: Sequence[str] | None = None) -> None:
    """Parse and dispatch commands for the package CLI.

    Args:
        argv: Optional argument list to parse. When omitted, the process argv is
            used.
    """

    configure_logging()

    parser = argparse.ArgumentParser(
        prog="mlkit",
        description=(
            "Train, score, and serve classification models with the "
            "local MLflow workflow."
        ),
        epilog=(
            "Examples:\n"
            "  mlkit train --config pipeline/churn/params.yaml\n"
            "  mlkit batch-predict --use_case churn --input_csv customer.csv --output_csv predictions.csv\n"
            "  mlkit serve --use_case churn --host 127.0.0.1 --port 8000 --reload"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")

    prepare_parser = subparsers.add_parser(
        "prepare-data",
        help="Convert raw CSV datasets into partitioned Parquet datasets.",
    )
    prepare_parser.add_argument("--use_case", required=True)
    prepare_parser.add_argument(
        "--input_csv",
        type=str,
        required=True,
        help="Input CSV file path.",
    )
    prepare_parser.add_argument(
        "--timestamp_column",
        type=str,
        default=None,
        help="Timestamp column used for partitioning (defaults to the use-case event time column).",
    )
    prepare_parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Remove exact duplicate source rows after validation.",
    )

    uci_parser = subparsers.add_parser(
        "fetch-and-prepare-uci",
        help="Fetch and prepare a UCI dataset snapshot.",
    )
    uci_parser.add_argument(
        "--dataset-id",
        type=int,
        required=True,
        help="UCI Machine Learning Repository dataset ID.",
    )
    uci_parser.add_argument(
        "--snapshot-dir",
        type=Path,
        required=True,
        help="Directory for the fetched feature, target, and metadata files.",
    )
    uci_parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Destination Parquet file for the combined features and targets.",
    )
    uci_parser.add_argument(
        "--use_case",
        help="Optional registered use case for validating the prepared data.",
    )
    uci_parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Remove exact duplicate source rows after validation and target mapping.",
    )
    uci_parser.add_argument(
        "--include-other",
        action="append",
        default=[],
        metavar="COLUMN",
        help="Include a named UCI Other-role column as a feature; repeat as needed.",
    )
    uci_parser.add_argument(
        "--map-target",
        nargs=3,
        action="append",
        default=[],
        metavar=("TARGET", "SOURCE_JSON", "RESULT_JSON"),
        help=(
            "Map a value in a normalized target column using non-null JSON scalars; "
            "repeat for every source value."
        ),
    )
    uci_parser.add_argument(
        "--select-target",
        help="Select one normalized target from a multi-target snapshot.",
    )
    uci_parser.add_argument(
        "--rename-column",
        nargs=2,
        action="append",
        default=[],
        metavar=("SOURCE", "DESTINATION"),
        help="Rename a normalized UCI column; repeat as needed.",
    )
    uci_parser.add_argument(
        "--date-column",
        nargs=2,
        action="append",
        default=[],
        metavar=("COLUMN", "FORMAT"),
        help="Parse a normalized date column using an explicit format.",
    )

    split_parser = subparsers.add_parser(
        "create-split",
        help="Create datasets using the use-case split strategy.",
    )
    split_parser.add_argument("--use_case", required=True)
    split_parser.add_argument(
        "--dataset_name",
        help="Partitioned dataset name for a temporal split.",
    )
    split_parser.add_argument(
        "--input_parquet",
        help="Parquet file for a random split (relative to the data directory).",
    )
    split_parser.add_argument(
        "--random_state",
        type=parse_seed,
        default=None,
        help="Random split seed (default: 42).",
    )
    split_parser.add_argument(
        "--split_random_state",
        type=parse_seed_override,
        help="Split seed override, or 'inherit' to use the root seed.",
    )
    split_parser.add_argument(
        "--validation_fraction",
        type=float,
        default=0.1,
        help="Fraction of records for threshold validation (default: 0.1).",
    )
    split_parser.add_argument(
        "--test_fraction",
        type=float,
        default=0.1,
        help="Fraction of records for testing (default: 0.1).",
    )
    split_parser.add_argument(
        "--monitoring_fraction",
        type=float,
        default=0.1,
        help="Fraction of records for monitoring (default: 0.1; zero disables it).",
    )
    split_parser.add_argument(
        "--start_date",
        help="Inclusive extraction start date.",
    )
    split_parser.add_argument(
        "--end_date",
        help="Inclusive extraction end date.",
    )
    split_parser.add_argument(
        "--split_name",
        default="default",
        help="Output filename prefix.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Train and evaluate a model from a YAML config.",
    )
    train_parser.add_argument(
        "--config", required=True, help="Training config file path."
    )
    train_parser.add_argument(
        "--random_state",
        type=parse_seed,
        help="Root random seed overriding the training config.",
    )
    train_parser.add_argument(
        "--training_random_state",
        type=lambda value: "inherit" if value == "inherit" else parse_seed(value),
        help="Tuning and CV seed override, or 'inherit'.",
    )
    train_parser.add_argument(
        "--model_random_state",
        type=lambda value: "inherit" if value == "inherit" else parse_seed(value),
        help="Estimator seed override, or 'inherit'.",
    )
    train_parser.add_argument(
        "--calibration_method",
        choices=("none", "sigmoid", "isotonic"),
        default=None,
        help="Calibration method for this training run.",
    )
    train_parser.add_argument(
        "--n_jobs",
        type=int,
        default=None,
        help=(
            "Total CPU job budget for this training run "
            "(positive integer or -1 for all available CPUs)."
        ),
    )
    tuning_group = train_parser.add_mutually_exclusive_group()
    tuning_group.add_argument(
        "--tune-model",
        nargs="?",
        const=True,
        type=_parse_boolean,
        default=None,
        help=("Override hyperparameter tuning (optionally provide true/false)."),
    )
    tuning_group.add_argument(
        "--no-tune-model",
        dest="tune_model",
        action="store_false",
        help="Disable hyperparameter tuning for this run.",
    )
    train_parser.set_defaults(tune_model=None)
    selection_group = train_parser.add_mutually_exclusive_group()
    selection_group.add_argument(
        "--select-features",
        nargs="?",
        const=True,
        type=_parse_boolean,
        default=None,
        help="Override transformed feature selection (optionally true/false).",
    )
    selection_group.add_argument(
        "--no-select-features",
        dest="select_features",
        action="store_false",
        help="Disable transformed feature selection for this run.",
    )
    train_parser.set_defaults(select_features=None)
    register_model_group = train_parser.add_mutually_exclusive_group()
    register_model_group.add_argument(
        "--register-model",
        nargs="?",
        const=True,
        type=_parse_boolean,
        default=None,
        help=(
            "Register the trained model (optionally provide true/false; "
            "without a value, this enables registration)."
        ),
    )
    register_model_group.add_argument(
        "--no-register-model",
        dest="register_model",
        action="store_false",
        help="Disable model registration for this run.",
    )
    train_parser.set_defaults(register_model=None)
    promote_model_group = train_parser.add_mutually_exclusive_group()
    promote_model_group.add_argument(
        "--promote-model",
        nargs="?",
        const=True,
        type=_parse_boolean,
        default=None,
        help=(
            "En-/disable model promotion (optionally provide true/false; "
            "without a value, promotion is enabled)."
        ),
    )
    promote_model_group.add_argument(
        "--no-promote-model",
        dest="promote_model",
        action="store_false",
        help="Disable model promotion for this run.",
    )
    train_parser.set_defaults(promote_model=None)

    batch_parser = subparsers.add_parser(
        "batch-predict",
        help="Generate batch predictions from CSV or Parquet data.",
    )
    batch_input = batch_parser.add_mutually_exclusive_group(required=True)
    batch_input.add_argument(
        "--input_csv",
        help="Input CSV filename under configured directory for raw data input.",
    )
    batch_input.add_argument(
        "--input_dataset",
        help="Parquet file or dataset under the configured data directory.",
    )
    batch_parser.add_argument(
        "--output_csv",
        help="Output CSV filename under DATA_DIR/<use_case>/predictions.",
    )
    batch_parser.add_argument(
        "--output_dataset",
        type=str,
        default="batch_predictions",
        help="Name of output dataset under the configured data directory.",
    )
    batch_parser.add_argument(
        "--index_col",
        required=False,
        default=None,
        help="Optional index column name for the input CSV.",
    )
    batch_parser.add_argument(
        "--start_date",
        type=str,
        help="Inclusive start date (partitioned input).",
    )
    batch_parser.add_argument(
        "--end_date",
        type=str,
        help="Inclusive end date (partitioned input).",
    )
    batch_parser.add_argument(
        "--timestamp_column",
        type=str,
        default=None,
        help="Timestamp column for partitioned input/output (defaults to the use-case time column).",
    )
    batch_parser.add_argument(
        "--add_prediction_timestamp",
        action="store_true",
        help="Add the UTC prediction time if the use-case event-time column is absent.",
    )
    batch_parser.add_argument(
        "--use_case",
        required=True,
        help="Name of the use case.",
    )
    batch_parser.add_argument(
        "--model_name",
        help="Registered model name (defaults to the configured serving model).",
    )
    batch_parser.add_argument(
        "--model_version",
        type=int,
        help="Exact registered model version; mutually exclusive with a manifest.",
    )
    batch_parser.add_argument(
        "--model_manifest",
        type=Path,
        help="Path of model manifest in configured data directory.",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the FastAPI prediction service.",
    )
    serve_parser.add_argument(
        "--host", default=None, help="Hostname for the API server."
    )
    serve_parser.add_argument(
        "--port",
        type=_parse_port,
        default=None,
        help="Port for the API server.",
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for local development.",
    )
    serve_parser.add_argument(
        "--use_case",
        default=os.environ.get("USE_CASE"),
        help="Registered use_case name (or set USE_CASE).",
    )
    serve_parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Registered model name to use with --model-version.",
    )
    serve_parser.add_argument(
        "--model-version",
        type=int,
        default=None,
        help="Exact registered model version; mutually exclusive with a manifest.",
    )
    serve_parser.add_argument(
        "--model_manifest",
        type=Path,
        help="Path of model manifest in configured data directory.",
    )

    ingest_prediction_log_parser = subparsers.add_parser(
        "ingest-prediction-logs",
        help="Convert API prediction logs into a partitioned Parquet dataset.",
    )
    ingest_prediction_log_parser.add_argument(
        "--dataset_name",
        type=str,
        default="api_predictions",
        help="Target dataset name.",
    )
    ingest_prediction_log_parser.add_argument("--use_case", required=True)
    ingest_prediction_log_parser.add_argument(
        "--timestamp_column",
        type=str,
        default=None,
        help="Timestamp column used for partitioning (defaults to the use-case event time column).",
    )

    ingest_error_log_parser = subparsers.add_parser(
        "ingest-error-logs",
        help="Convert API prediction error logs into a partitioned Parquet dataset.",
    )
    ingest_error_log_parser.add_argument(
        "--dataset_name",
        type=str,
        default="api_errors",
        help="Target dataset name.",
    )
    ingest_error_log_parser.add_argument("--use_case", required=True)
    ingest_error_log_parser.add_argument(
        "--timestamp_column",
        type=str,
        default=None,
        help="Timestamp column used for partitioning (defaults to the use-case event time column).",
    )

    monitor_parser = subparsers.add_parser(
        "monitor",
        help="Monitor prediction quality based on files or partitioned datasets.",
    )
    monitor_parser.add_argument("--use_case", required=True)
    monitor_reference = monitor_parser.add_mutually_exclusive_group(required=True)
    monitor_reference.add_argument(
        "--reference_csv",
        type=Path,
        help="Path to the labeled reference CSV file.",
    )
    monitor_reference.add_argument(
        "--reference_dataset",
        type=str,
        help="Name of partitioned reference dataset in configured data directory.",
    )
    monitor_source = monitor_parser.add_mutually_exclusive_group(required=True)
    monitor_source.add_argument(
        "--analysis_csv",
        type=Path,
        help="Path to the scored analysis CSV file.",
    )
    monitor_source.add_argument(
        "--prediction_log",
        type=Path,
        help="API prediction JSONL path; defaults to the configured serving log.",
    )
    monitor_source.add_argument(
        "--api",
        action="store_true",
        help="Monitor the configured API prediction and error logs.",
    )
    monitor_source.add_argument(
        "--analysis_dataset",
        type=str,
        help="Name of partitioned analysis dataset in configured data directory.",
    )
    monitor_errors = monitor_parser.add_mutually_exclusive_group()
    monitor_errors.add_argument(
        "--error_log",
        type=Path,
        help="API prediction error JSONL path (API file mode only).",
    )
    monitor_errors.add_argument(
        "--error_dataset",
        type=str,
        help="Name of partitioned error dataset in the configured data directory.",
    )
    monitor_parser.add_argument(
        "--timestamp_column",
        type=str,
        default=None,
        help=(
            "Timestamp/partition column for datasets. Defaults to the selected "
            "use-case event time column."
        ),
    )
    monitor_parser.add_argument(
        "--model_name",
        type=str,
        help="Registered model name to include in MLflow monitoring tags.",
    )
    monitor_parser.add_argument(
        "--model_version",
        type=int,
        help="Exact model version to include in the monitoring report.",
    )
    monitor_parser.add_argument(
        "--model_manifest",
        type=Path,
        help="Path of model manifest in configured data directory.",
    )
    monitor_parser.add_argument(
        "--mlflow_experiment_name",
        type=str,
        help="MLflow experiment name for logging the monitoring run.",
    )
    monitor_parser.add_argument(
        "--run_name",
        type=str,
        help="MLflow run name (default: monitoring).",
    )
    monitor_parser.add_argument(
        "--reference_name",
        type=str,
        help="Reference input label for MLflow monitoring tags.",
    )
    monitor_parser.add_argument(
        "--analysis_name",
        type=str,
        help="Analysis input label for MLflow monitoring tags.",
    )
    monitor_parser.add_argument(
        "--source_reference",
        choices=("batch", "api"),
        help="Source label for partitioned reference data (default: batch).",
    )
    monitor_parser.add_argument(
        "--source_analysis",
        choices=("batch", "api"),
        help="Source label for partitioned analysis data (default: api).",
    )
    monitor_parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for monitoring reports.",
    )

    forecast_prepare = subparsers.add_parser(
        "forecast-prepare", help="Fetch and prepare forecast data."
    )
    forecast_prepare.add_argument(
        "--use-case", required=True, help="Name of the forecasting use case."
    )
    forecast_prepare.add_argument(
        "--dataset-id", type=int, required=True, help="UCI dataset ID."
    )
    forecast_prepare.add_argument(
        "--snapshot-dir",
        type=Path,
        required=True,
        help="Directory for the UCI snapshot.",
    )
    forecast_prepare.add_argument(
        "--dataset-name",
        required=True,
        help="Name of the month-partitioned prepared dataset under the data directory.",
    )
    forecast_prepare.add_argument(
        "--max-target-gap",
        type=int,
        default=None,
        help="Forward-fill target gaps up to this many frequency steps.",
    )

    forecast_train = subparsers.add_parser(
        "forecast-train", help="Train and log a forecasting model."
    )
    forecast_train.add_argument(
        "--config", type=Path, required=True, help="Path to forecast training YAML."
    )
    forecast_train.add_argument(
        "--dataset-name",
        required=True,
        help="Name of the prepared dataset; training.start/end in the config "
        "select the time range.",
    )
    forecast_train.add_argument(
        "--manifest",
        type=Path,
        help="Output path for the model manifest. Defaults to "
        "manifests/{use_case}-{model_alias}-forecast.json under the data directory.",
    )
    forecast_train.add_argument(
        "--metrics", type=Path, help="Optional output path for aggregate metrics JSON."
    )
    forecast_train.add_argument(
        "--future-covariates",
        type=Path,
        help="Future covariates for the model example.",
    )
    forecast_train.add_argument(
        "--random_state",
        type=parse_seed,
        help="Root random seed overriding the config.",
    )
    forecast_train.add_argument(
        "--training_random_state",
        type=lambda value: "inherit" if value == "inherit" else parse_seed(value),
        help="Tuning and SHAP seed override, or 'inherit'.",
    )
    forecast_train.add_argument(
        "--model_random_state",
        type=lambda value: "inherit" if value == "inherit" else parse_seed(value),
        help="Estimator seed override, or 'inherit'.",
    )

    forecast_windows = subparsers.add_parser(
        "forecast-plot-windows",
        help="Visualize prospective forecast validation windows.",
    )
    forecast_windows.add_argument(
        "--config", type=Path, required=True, help="Forecast config path."
    )
    forecast_windows.add_argument(
        "--dataset-name", required=True, help="Prepared dataset name."
    )
    forecast_windows.add_argument("--start", help="Inclusive training range start.")
    forecast_windows.add_argument("--end", help="Inclusive training range end.")
    forecast_windows.add_argument("--horizon", type=int, help="Window length.")
    forecast_windows.add_argument(
        "--step-size", type=int, help="Distance between origins."
    )
    forecast_windows.add_argument(
        "--num-validation-windows", type=int, help="Number of validation windows."
    )
    forecast_windows.add_argument("--series", help="Series ID to plot.")

    forecast_predict = subparsers.add_parser(
        "forecast-predict", help="Predict using an exact logged forecast model."
    )
    forecast_predict.add_argument(
        "--use-case", required=True, help="Name of the forecasting use case."
    )
    forecast_predict.add_argument(
        "--dataset-name", required=True, help="Name of the prepared dataset."
    )
    forecast_predict.add_argument(
        "--start", help="Inclusive start of the history to read; requires --end."
    )
    forecast_predict.add_argument(
        "--end", help="Inclusive end of the history to read; requires --start."
    )
    forecast_predict.add_argument(
        "--manifest", type=Path, required=True, help="Path to the model manifest."
    )
    forecast_predict.add_argument(
        "--output", type=Path, required=True, help="Output Parquet path for forecasts."
    )
    forecast_predict.add_argument(
        "--future-covariates", type=Path, help="Future covariates Parquet file."
    )

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        raise SystemExit(0)

    needs_serving = args.command in {"serve", "batch-predict"}
    if needs_serving:
        settings = (
            ServingSettings(api_port=args.port)
            if args.command == "serve" and args.port is not None
            else ServingSettings()
        )
    else:
        settings = RuntimeSettings()

    if args.command == "forecast-prepare":
        from .data.uci import fetch_uci_snapshot
        from .forecasting.config import ForecastPreparationConfig
        from .forecasting.preparation import get_uci_forecasting_preparation
        from .forecasting.preparation_pipeline import prepare_uci_forecasting_snapshot
        from .use_cases import get_forecasting_use_case

        if args.dataset_id < 1:
            forecast_prepare.error("--dataset-id must be a positive integer.")
        try:
            preparation_config = ForecastPreparationConfig(
                max_target_gap=args.max_target_gap
            )
        except ValueError as exc:
            forecast_prepare.error(f"Invalid --max-target-gap: {exc}")
        use_case = get_forecasting_use_case(args.use_case)
        preparation = get_uci_forecasting_preparation(args.use_case)

        fetch_uci_snapshot(
            dataset_id=args.dataset_id,
            snapshot_dir=args.snapshot_dir,
            include_other=preparation.include_other,
        )
        prepare_uci_forecasting_snapshot(
            snapshot_dir=args.snapshot_dir,
            dataset_name=args.dataset_name,
            use_case=use_case,
            preparation=preparation,
            max_target_gap=preparation_config.max_target_gap,
        )
        return

    if args.command == "forecast-plot-windows":
        from .forecasting.window_plot import (
            format_window_report,
            plot_forecast_windows_job,
            show_validation_windows,
        )

        result = plot_forecast_windows_job(
            config_path=args.config,
            dataset_name=args.dataset_name,
            start=args.start,
            end=args.end,
            horizon=args.horizon,
            step_size=args.step_size,
            num_validation_windows=args.num_validation_windows,
            series=args.series,
            settings=settings,
        )
        print(format_window_report(result))
        show_validation_windows(result)
        if result.issues:
            raise SystemExit(1)
        return

    if args.command == "forecast-train":
        from .forecasting.jobs.training import train_forecasting_job

        train_forecasting_job(
            config_path=args.config,
            dataset_name=args.dataset_name,
            manifest_path=args.manifest,
            metrics_path=args.metrics,
            random_state=args.random_state,
            training_random_state=args.training_random_state,
            model_random_state=args.model_random_state,
            **(
                {"future_covariates": args.future_covariates}
                if args.future_covariates is not None
                else {}
            ),
        )
        return

    if args.command == "forecast-predict":
        from .forecasting.jobs.batch import predict_forecasting_job

        predict_forecasting_job(
            use_case_name=args.use_case,
            dataset_name=args.dataset_name,
            manifest_path=args.manifest,
            output_path=args.output,
            start=args.start,
            end=args.end,
            **(
                {"future_covariates": args.future_covariates}
                if args.future_covariates is not None
                else {}
            ),
        )
        return

    if args.command == "fetch-and-prepare-uci":
        from .data.uci import (
            fetch_uci_snapshot,
            parse_target_mappings,
            prepare_uci_snapshot,
        )
        from .use_cases import get_use_case

        try:
            target_mappings = parse_target_mappings(args.map_target)
            if len(dict(args.rename_column)) != len(args.rename_column):
                raise ValueError("UCI column rename sources must be unique.")
            if len(dict(args.date_column)) != len(args.date_column):
                raise ValueError("UCI date columns must be unique.")
        except ValueError as exc:
            uci_parser.error(str(exc))
        use_case = get_use_case(args.use_case) if args.use_case else None
        if args.include_other:
            fetch_uci_snapshot(
                args.dataset_id, args.snapshot_dir, include_other=args.include_other
            )
        else:
            fetch_uci_snapshot(args.dataset_id, args.snapshot_dir)
        prepare_uci_snapshot(
            args.snapshot_dir,
            args.output_path,
            target_mappings=target_mappings,
            use_case=use_case,
            deduplicate=args.deduplicate,
            select_target=args.select_target,
            column_renames=dict(args.rename_column),
            date_columns=dict(args.date_column),
        )
        return

    if args.command == "prepare-data":
        from .data import load_raw_data, validate_data
        from .data.deduplication import deduplicate_prepared_data
        from .data.storage import write_parquet_dataset
        from .use_cases import get_use_case

        use_case = get_use_case(args.use_case)
        df = load_raw_data(file_name=args.input_csv, data_dir=settings.data_dir / "raw")
        validated = validate_data(df=df, use_case=use_case)
        df = deduplicate_prepared_data(df, validated) if args.deduplicate else validated

        write_parquet_dataset(
            df=df,
            dataset_name="partitioned",
            timestamp_column=args.timestamp_column or use_case.event_time_column,
            overwrite_partitions=True,
            settings=settings,
        )

        return

    if args.command == "create-split":
        from .data.splitting import create_split
        from .use_cases import get_use_case

        use_case = get_use_case(args.use_case)
        try:
            split_metadata = create_split(
                use_case=use_case,
                dataset_name=args.dataset_name,
                input_parquet=args.input_parquet,
                split_name=args.split_name,
                start_date=args.start_date,
                end_date=args.end_date,
                validation_fraction=args.validation_fraction,
                test_fraction=args.test_fraction,
                monitoring_fraction=args.monitoring_fraction,
                random_state=resolve_seed(
                    args.random_state if args.random_state is not None else 42,
                    args.split_random_state,
                ),
                settings=settings,
            )
        except ValueError as exc:
            split_parser.error(str(exc))
        logger.info("Split created with metadata: %s", split_metadata)

        return

    if args.command == "train":
        from .training.jobs import run_training_job

        result = run_training_job(
            config_file=args.config,
            calibration_method=args.calibration_method,
            n_jobs=args.n_jobs,
            tune_model=args.tune_model,
            select_features=args.select_features,
            register_model=args.register_model,
            promote_model=args.promote_model,
            settings=settings,
            random_state=args.random_state,
            training_random_state=args.training_random_state,
            model_random_state=args.model_random_state,
        )
        logger.info(
            "Successfully trained %s model: %s",
            result.model_config["model_name"],
            result.metrics,
        )
        return

    if args.command == "batch-predict":
        is_csv_input = args.input_csv is not None
        if is_csv_input and args.output_csv is None:
            parser.error("CSV input requires --output_csv.")
        if not is_csv_input and args.output_csv is not None:
            parser.error("Partitioned input cannot use --output_csv.")
        if (args.start_date is None) != (args.end_date is None):
            parser.error("--start_date and --end_date must be provided together.")
        if is_csv_input and (args.start_date is not None or args.end_date is not None):
            parser.error("Date bounds can only be used with partitioned input.")
        if not is_csv_input and args.index_col is not None:
            parser.error("--index_col can only be used with CSV input.")
        if args.model_manifest is not None and (
            args.model_name is not None or args.model_version is not None
        ):
            parser.error(
                "--model_manifest cannot be combined with --model_name or --model_version."
            )
        if (args.model_name is None) != (args.model_version is None):
            parser.error("--model_name and --model_version must be provided together.")

        from .serving.batch import run_batch_prediction
        from .use_cases import get_use_case

        use_case = get_use_case(args.use_case)
        timestamp_column = args.timestamp_column or use_case.time_column
        if (
            not is_csv_input
            and timestamp_column is None
            and args.start_date is not None
        ):
            parser.error("Date bounds require a timestamp column.")

        manifest = None
        if args.model_manifest is not None:
            from .tracking import TrainingManifest

            model_manifest_file = settings.data_dir / args.model_manifest
            manifest = TrainingManifest.read(model_manifest_file)

        if is_csv_input:
            from .data import load_raw_data

            input_dir = settings.data_dir / "raw"
            df = load_raw_data(
                file_name=args.input_csv,
                index_col=args.index_col,
                data_dir=input_dir,
            )
            df_pred = run_batch_prediction(
                df=df,
                use_case=use_case,
                model_name=None if manifest is not None else args.model_name,
                model_version=None if manifest is not None else args.model_version,
                manifest=manifest,
                settings=settings,
                add_prediction_timestamp=args.add_prediction_timestamp,
            )

            output_path = settings.data_dir / "csv_predictions" / args.output_csv
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df_pred.to_csv(output_path)
            logger.info("Batch prediction output written to '%s'.", output_path)
        else:
            from .data.storage import (
                read_parquet_dataset,
                write_parquet_dataset,
            )

            df = read_parquet_dataset(
                dataset_name=args.input_dataset,
                timestamp_column=(
                    None
                    if args.add_prediction_timestamp and args.start_date is None
                    else timestamp_column
                ),
                start=args.start_date,
                end=args.end_date,
                settings=settings,
            )
            df_pred = run_batch_prediction(
                df=df,
                use_case=use_case,
                model_name=None if manifest is not None else args.model_name,
                model_version=None if manifest is not None else args.model_version,
                manifest=manifest,
                settings=settings,
                add_prediction_timestamp=args.add_prediction_timestamp,
            )
            write_parquet_dataset(
                df=df_pred,
                dataset_name=args.output_dataset,
                timestamp_column=timestamp_column,
                overwrite_partitions=True,
                settings=settings,
            )
            logger.info(
                "Batch prediction dataset written to '%s'.",
                args.output_dataset,
            )
        return

    if args.command == "serve":
        if not args.use_case:
            parser.error("--use_case or USE_CASE is required.")
        if (
            args.model_manifest is None
            and args.model_name is None
            and not os.environ.get("MODEL_NAME")
        ):
            parser.error(
                "Provide --model_manifest or set MODEL_NAME for registry-backed serving."
            )
        if args.model_manifest is not None and (
            args.model_name is not None or args.model_version is not None
        ):
            parser.error(
                "--model_manifest cannot be combined with --model_name or --model_version."
            )
        if (args.model_name is None) != (args.model_version is None):
            parser.error("--model_name and --model_version must be provided together.")
        os.environ["USE_CASE"] = args.use_case

        if args.model_manifest is not None:
            os.environ["MODEL_MANIFEST"] = str(settings.data_dir / args.model_manifest)

        if args.model_name is not None and args.model_version is not None:
            os.environ.pop("MODEL_MANIFEST", None)
            os.environ["MODEL_NAME"] = args.model_name
            os.environ["MODEL_VERSION"] = str(args.model_version)

        import uvicorn

        uvicorn.run(
            "mlkit.serving.api:create_app_from_environment",
            host=args.host if args.host is not None else settings.api_host,
            port=settings.api_port,
            reload=args.reload,
            factory=True,
        )
        return

    if args.command == "ingest-prediction-logs":
        from .data.ingestion import ingest_prediction_logs
        from .use_cases import get_use_case

        ingest_prediction_logs(
            dataset_name=args.dataset_name,
            timestamp_column=args.timestamp_column
            or get_use_case(args.use_case).event_time_column,
            settings=settings,
        )
        return

    if args.command == "ingest-error-logs":
        from .data.ingestion import ingest_error_logs
        from .use_cases import get_use_case

        ingest_error_logs(
            dataset_name=args.dataset_name,
            timestamp_column=args.timestamp_column
            or get_use_case(args.use_case).event_time_column,
            settings=settings,
        )
        return

    if args.command == "monitor":
        dataset_mode = args.reference_dataset is not None
        if dataset_mode != (args.analysis_dataset is not None):
            parser.error(
                "--reference_dataset and --analysis_dataset must be used together."
            )
        if args.error_dataset is not None and not dataset_mode:
            parser.error("--error_dataset can only be used with dataset inputs.")
        if args.error_log is not None and (
            dataset_mode or (args.prediction_log is None and not args.api)
        ):
            parser.error("--error_log can only be used with API file inputs.")
        if not dataset_mode and (
            args.source_reference is not None or args.source_analysis is not None
        ):
            parser.error(
                "--source_reference and --source_analysis can only be used with "
                "dataset inputs."
            )
        if args.model_manifest is not None and (
            args.model_name is not None or args.model_version is not None
        ):
            parser.error(
                "--model_manifest cannot be combined with --model_name or "
                "--model_version."
            )

        model_name = args.model_name
        model_version = args.model_version
        if args.model_manifest is not None:
            from .tracking import TrainingManifest

            manifest = TrainingManifest.read(settings.data_dir / args.model_manifest)
            if manifest.model.model_version is None:
                parser.error(
                    "Monitoring requires a registered model; this manifest identifies "
                    "an unregistered training run."
                )
            model_name = manifest.model.model_name
            model_version = manifest.model.model_version
        from .use_cases import get_use_case

        use_case = get_use_case(args.use_case)

        output_dir = (
            args.output_dir
            if args.output_dir is not None
            else settings.data_dir / "monitoring"
        )
        if dataset_mode:
            from .data import read_parquet_dataset
            from .monitoring.core import build_monitoring_report

            source_reference = args.source_reference or "batch"
            source_analysis = args.source_analysis or "api"
            reference_timestamp_column = args.timestamp_column or use_case.time_column
            dataset_timestamp_column = (
                args.timestamp_column or use_case.event_time_column
            )
            reference = read_parquet_dataset(
                dataset_name=args.reference_dataset,
                timestamp_column=reference_timestamp_column,
                settings=settings,
            )
            analysis = read_parquet_dataset(
                dataset_name=args.analysis_dataset,
                timestamp_column=dataset_timestamp_column,
                settings=settings,
            )
            errors = (
                read_parquet_dataset(
                    dataset_name=args.error_dataset,
                    timestamp_column=dataset_timestamp_column,
                    settings=settings,
                )
                if args.error_dataset is not None
                else None
            )
            for df, time_column in (
                (reference, reference_timestamp_column),
                (analysis, dataset_timestamp_column),
                (errors, dataset_timestamp_column),
            ):
                if (
                    df is not None
                    and time_column is not None
                    and time_column != use_case.event_time_column
                    and use_case.event_time_column not in df.columns
                ):
                    df.rename(
                        columns={time_column: use_case.event_time_column}, inplace=True
                    )
            report_kwargs: dict[str, object] = {
                "reference": reference,
                "analysis": analysis,
                "use_case": use_case,
                "source_reference": source_reference,
                "source_analysis": source_analysis,
                "errors": errors,
                "output_dir": output_dir,
            }
            if model_version is not None:
                report_kwargs["model_version"] = model_version
            report = build_monitoring_report(**report_kwargs)
        else:
            from .monitoring.core import run_monitoring

            prediction_log = args.prediction_log
            if args.api and prediction_log is None:
                prediction_log = settings.prediction_log_path
            error_log = args.error_log
            if (args.api or prediction_log is not None) and error_log is None:
                error_log = settings.error_log_path
            report_kwargs = {
                "reference_csv": args.reference_csv,
                "analysis_csv": args.analysis_csv,
                "prediction_log": prediction_log,
                "error_log": error_log,
                "use_case": use_case,
                "output_dir": output_dir,
            }
            if model_version is not None:
                report_kwargs["model_version"] = model_version
            report = run_monitoring(**report_kwargs)

        if args.mlflow_experiment_name is not None or args.run_name is not None:
            from .monitoring.core import log_monitoring_run

            reference_input = args.reference_dataset or str(args.reference_csv)
            if args.analysis_dataset is not None:
                analysis_input = args.analysis_dataset
            elif args.analysis_csv is not None:
                analysis_input = str(args.analysis_csv)
            else:
                analysis_input = str(args.prediction_log or "api")
            tags = {
                "reference_input": reference_input,
                "analysis_input": analysis_input,
                "reference_name": args.reference_name or reference_input,
                "analysis_name": args.analysis_name or analysis_input,
            }
            if model_name is not None:
                tags["model_name"] = model_name
            if model_version is not None:
                tags["model_version"] = str(model_version)
            log_monitoring_run(
                report,
                experiment_name=(
                    args.mlflow_experiment_name or settings.mlflow_experiment_name
                ),
                run_name=args.run_name or "monitoring",
                tags=tags,
                settings=settings,
            )
        return

    parser.print_help()
    raise SystemExit(1)
