"""Load prediction data, calculate monitoring metrics, and write reports."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Any

import mlflow
import nannyml as nml
import numpy as np
import pandas as pd
from nannyml.chunk import Chunk, Chunker
from pydantic import TypeAdapter
from sklearn.metrics import (
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from mlkit.classification.probabilities import validate_and_align_probabilities
from mlkit.config import RuntimeSettings
from mlkit.data import normalize_strings, read_jsonl_log, validate_data
from mlkit.use_cases import ContinuousTargetValues, UseCase

logger = logging.getLogger(__name__)

PRED_VALUE_COLUMN = "predicted_value"
PERIOD_COLUMN = "period"
MODEL_VERSION_COLUMN = "model_version"
CHUNK_COLUMN = "chunk"
AGGREGATION_COLUMNS = [PERIOD_COLUMN, MODEL_VERSION_COLUMN, CHUNK_COLUMN]
UNDATED_REFERENCE_CHUNKS = 6


class _AssignedChunker(Chunker):
    """Split data using the chunk assignments made during preparation."""

    def _split(self, data: pd.DataFrame) -> list[Chunk]:
        return [
            Chunk(key=str(key), data=group)
            for key, group in data.groupby(CHUNK_COLUMN, sort=True)
        ]


@dataclass(frozen=True)
class MonitoringReport:
    """Monitoring summary and detailed NannyML results."""

    summary: pd.DataFrame
    summary_path: Path | None = None


def _read_scored_csv(
    path: Path,
) -> pd.DataFrame:
    """Read a scored CSV file and normalize its column names.

    Args:
        path: Path to the scored CSV to load.

    Returns:
        A pandas DataFrame containing the CSV contents with normalized column
        names.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV file does not exist: {path}")

    df = pd.read_csv(path)
    df.columns = normalize_strings(df.columns)
    return df


def _event_log_to_df(path: Path | None, event: str, use_case: UseCase) -> pd.DataFrame:
    """Load a JSONL event log and validate essential columns.

    Args:
        path: Path to the JSONL log file.
        event: Expected event name for all records in the log, such as
            "prediction" or "prediction_error".
        use_case: Contract defining the timestamp field in the event records.

    Returns:
        A DataFrame with normalized event data, including any UTC timestamp
        converted to a naive datetime and numeric latency values.

    Raises:
        ValueError: If the log file is missing, contains the wrong event type,
            or omits required fields.
    """
    if path is None:
        if event == "prediction_error":
            logger.warning("No %s log supplied; treating as empty.", event)
            return pd.DataFrame()
        raise ValueError(f"{event} log path is required.")

    if event == "prediction" and not path.exists():
        raise ValueError(f"{event} log path '{path}' does not exist.")

    df = read_jsonl_log(jsonl_path=path)

    if df.empty:
        logger.warning(f"{event} log '{path}' does not contain any (valid) records.")
        return df
    else:
        all_records_prediction_events = (df["event"] == event).all()
        if not all_records_prediction_events:
            raise ValueError(f"Log '{path}' contains events other than {event}.")

    time_column = use_case.event_time_column
    required = {MODEL_VERSION_COLUMN, "latency_ms"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{event} event is missing columns: {', '.join(sorted(missing))}."
        )

    if time_column in df:
        df[time_column] = pd.to_datetime(
            df[time_column],
            utc=True,
            errors="raise",
        ).dt.tz_localize(None)
    df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="coerce")
    return df


def _prepare_validated_df(
    df: pd.DataFrame,
    name: str,
    source: str,
    use_case: UseCase,
    require_predictions: bool = True,
    require_target: bool = False,
    require_features: bool = False,
) -> pd.DataFrame:
    """Normalize, validate, and assign chunks to a monitoring cohort.

    Args:
        df: Input DataFrame to sanitize and validate.
        name: Cohort period, either "reference" or "analysis".
        source: Source label for the cohort, such as "batch" or "api".
        use_case: Input, target, and timestamp contract to validate.
        require_predictions: Whether prediction columns must exist and satisfy
            probability/class constraints.
        require_target: Whether the target column is required and must contain
            all declared classes.
        require_features: Whether feature columns must be present and validated.

    Returns:
        A DataFrame with source, period, model version, optional monthly
        timestamp, and a chunk identifier shared by all report calculations.

    Raises:
        ValueError: If required inputs, labels, or model features are missing or
            invalid, timestamps are partially missing, or an undated reference
            has fewer than six rows per model.
    """
    df = df.reset_index(drop=True)
    df.columns = normalize_strings(df.columns)

    df.insert(0, "source", source)
    df.insert(1, PERIOD_COLUMN, name)

    if require_features:
        missing_features = set(use_case.feature_columns).difference(set(df.columns))
        if missing_features:
            raise ValueError(
                f"{name} data is missing model input / feature columns: "
                f"{', '.join(sorted(missing_features))}."
            )
        _ = validate_data(df, use_case)

    time_column = use_case.event_time_column
    if CHUNK_COLUMN in df:
        raise ValueError(f"{name} data contains reserved column '{CHUNK_COLUMN}'.")
    if time_column not in df:
        df[time_column] = pd.NaT
    required = {MODEL_VERSION_COLUMN}
    classes = use_case.class_labels if use_case.task == "classification" else ()
    multiclass = len(classes) > 2
    probability_columns = [f"predicted_probability_{value}" for value in classes]
    if require_predictions:
        required.update(
            [PRED_VALUE_COLUMN]
            if use_case.task == "regression"
            else [PRED_VALUE_COLUMN, *probability_columns]
        )
    if require_target:
        required.add(use_case.target_column)
    missing = required.difference(set(df.columns))
    if missing:
        raise ValueError(
            f"{name} data is missing required columns: {', '.join(sorted(missing))}."
        )

    if require_predictions and use_case.task == "regression":
        df[PRED_VALUE_COLUMN] = pd.to_numeric(df[PRED_VALUE_COLUMN], errors="raise")
        if not np.isfinite(df[PRED_VALUE_COLUMN]).all():
            raise ValueError(f"{name} data contains nonfinite predictions.")
    elif require_predictions and use_case.task == "classification":
        for column in probability_columns:
            df[column] = pd.to_numeric(df[column], errors="raise")
        probabilities = validate_and_align_probabilities(
            probabilities=df[probability_columns].to_numpy(),
            model_classes=use_case.class_labels,
            target_classes=use_case.class_labels,
        )
        df[PRED_VALUE_COLUMN] = pd.to_numeric(df[PRED_VALUE_COLUMN], errors="raise")
        if not df[PRED_VALUE_COLUMN].isin(use_case.class_labels).all():
            raise ValueError(
                f"{name} data contains predicted classes outside {set(use_case.class_labels)}."
            )
        if multiclass and not np.array_equal(
            df[PRED_VALUE_COLUMN].to_numpy(),
            np.asarray(use_case.class_labels)[probabilities.argmax(axis=1)],
        ):
            raise ValueError(
                f"{name} predicted classes do not match probability argmax."
            )
        df[PRED_VALUE_COLUMN] = df[PRED_VALUE_COLUMN].astype(int)

    if require_target and df[use_case.target_column].isna().any():
        raise ValueError(
            f"{name} data must contain a target label for every row / record."
        )
    if (
        require_target
        and use_case.task == "classification"
        and set(df[use_case.target_column]) != set(use_case.class_labels)
    ):
        raise ValueError(
            f"{name} data must contain all target classes {use_case.class_labels}."
        )
    if (
        use_case.task == "classification"
        and use_case.target_column in df
        and not df[use_case.target_column].dropna().isin(use_case.class_labels).all()
    ):
        raise ValueError(f"{name} data contains unknown target labels.")
    if use_case.task == "regression" and use_case.target_column in df:
        target = df[use_case.target_column]
        assert isinstance(use_case.target_values, ContinuousTargetValues)
        adapter = TypeAdapter(use_case.target_values.annotation)
        for value in target.dropna():
            adapter.validate_python(value)

    timestamps = pd.to_datetime(df[time_column], errors="raise", utc=True)
    if timestamps.isna().any() and timestamps.notna().any():
        raise ValueError(f"{name} data contains missing timestamps.")
    df[time_column] = (
        timestamps.dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    )
    df[MODEL_VERSION_COLUMN] = df[MODEL_VERSION_COLUMN].astype(int)

    if timestamps.notna().any():
        df[CHUNK_COLUMN] = df[time_column].dt.strftime("%Y-%m")
    elif name == "reference" and not df.empty:
        df[CHUNK_COLUMN] = ""
        for indices in df.groupby(MODEL_VERSION_COLUMN).indices.values():
            if len(indices) < UNDATED_REFERENCE_CHUNKS:
                raise ValueError("Undated references need at least six rows per model.")
            positions = np.random.default_rng(42).permutation(indices)
            for index, chunk_positions in enumerate(
                np.array_split(positions, UNDATED_REFERENCE_CHUNKS)
            ):
                df.loc[chunk_positions, CHUNK_COLUMN] = f"{index:02d}_ref"
    else:
        df[CHUNK_COLUMN] = "undated"

    return df


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten nested column labels from a NannyML result into plain strings.

    Args:
        df: DataFrame whose columns may be a pandas MultiIndex.

    Returns:
        A copy of the DataFrame with flat column names.
    """
    flattened = df.copy()
    if isinstance(flattened.columns, pd.MultiIndex):
        flattened.columns = [
            "__".join(str(part) for part in column if str(part))
            for column in flattened.columns
        ]
    else:
        flattened.columns = [str(column) for column in flattened.columns]
    return flattened


def _extract_columns(df: pd.DataFrame, name_set: set) -> list:
    """Return columns whose final segment matches a target name set.

    Args:
        df: DataFrame with flattened column names.
        name_set: Set of expected suffix names to match.

    Returns:
        A list of column names whose last suffix is contained in ``name_set``.
    """
    return [column for column in df.columns if column.split("__")[-1] in name_set]


def _drift_alert_summary(
    result: Any, model_version: int, calculator_name: str
) -> pd.DataFrame:
    """Summarize alert counts for a drift calculator result.

    Args:
        result: NannyML result object containing drift alerts.
        model_version: Model version ID used to label the output rows.
        calculator_name: Prefix used for naming the alert metric column.

    Returns:
        A DataFrame with period, model version, chunk ID, and alert count per
        monitored chunk.

    Raises:
        KeyError: If the result lacks period, chunk key, or alert columns.
    """
    raw = _flatten_columns(result.to_df())

    period_columns = _extract_columns(df=raw, name_set={"period"})
    chunk_columns = _extract_columns(df=raw, name_set={"key"})
    alert_columns = _extract_columns(df=raw, name_set={"alert"})

    if not period_columns:
        raise KeyError(f"'period' not in {calculator_name} results.")
    if not chunk_columns:
        raise KeyError(f"Chunk key not found in {calculator_name} results.")
    if not alert_columns:
        raise KeyError(f"No 'alert' columns in {calculator_name} results.")

    alerts = raw[alert_columns].astype("boolean").sum(axis=1, min_count=1)

    return pd.DataFrame(
        {
            PERIOD_COLUMN: raw[period_columns[0]],
            MODEL_VERSION_COLUMN: model_version,
            CHUNK_COLUMN: raw[chunk_columns[0]],
            f"{calculator_name}_alert_count": alerts,
        }
    )


def _nml_summary(result: Any, model_version: int, calculator_name: str) -> pd.DataFrame:
    """Convert result from a NannyML calculator run into a summary DataFrame
    covering included metrics.

    Args:
        result: NannyML result object to summarize.
        model_version: Model version ID mapped to the summary rows.
        calculator_name: Prefix used for the generated metric columns.

    Returns:
        A DataFrame that includes period, model version, chunk ID, and metrics
        for each chunk.

    Raises:
        KeyError: If period, chunk key, or value columns are not present.
    """
    raw = _flatten_columns(result.to_df())

    period_columns = _extract_columns(df=raw, name_set={"period"})
    chunk_columns = _extract_columns(df=raw, name_set={"key"})
    value_columns = _extract_columns(df=raw, name_set={"value"})

    if not period_columns:
        raise KeyError(f"'period' not in {calculator_name} results.")
    if not chunk_columns:
        raise KeyError(f"Chunk key not found in {calculator_name} results.")
    if not value_columns:
        raise KeyError(f"No estimated metric values in {calculator_name} results.")

    summary = pd.DataFrame(
        {
            PERIOD_COLUMN: raw[period_columns[0]],
            MODEL_VERSION_COLUMN: model_version,
            CHUNK_COLUMN: raw[chunk_columns[0]],
        }
    )
    for col in value_columns:
        col_name = calculator_name + "_" + col.split("__")[0]
        summary[col_name] = raw[col]
    return summary


def _base_summary(
    reference: pd.DataFrame,
    analysis: pd.DataFrame,
    target_classes: tuple[int, ...] = (0, 1),
) -> pd.DataFrame:
    """Aggregate the main prediction metrics for both reference and analysis cohorts.

    Args:
        reference: Reference cohort DataFrame used as the historical baseline.
        analysis: Analysis cohort DataFrame covering monitored period.
        target_classes: Declared classes used to name probability and rate columns.

    Returns:
        A grouped DataFrame with prediction counts, per-class probabilities and
        predicted class rates for each source and chunk.
    """
    combined = pd.concat([reference, analysis], ignore_index=True)
    grouped = combined.groupby(["source", *AGGREGATION_COLUMNS], dropna=False)
    aggregations = {
        "prediction_count": (PRED_VALUE_COLUMN, "size"),
        **{
            f"avg_predicted_probability_{value}": (
                f"predicted_probability_{value}",
                "mean",
            )
            for value in target_classes
        },
        **{
            f"predicted_class_{value}_rate": (
                PRED_VALUE_COLUMN,
                lambda series, label=value: (series == label).mean(),
            )
            for value in target_classes
        },
    }
    return grouped.agg(**aggregations).reset_index()


def _actual_metrics(
    reference: pd.DataFrame,
    analysis: pd.DataFrame,
    target_column: str,
    target_classes: tuple[int, ...] = (0, 1),
) -> pd.DataFrame:
    """Calculate realized classification metrics from labeled input data.

    Args:
        reference: Reference cohort DataFrame used as the historical baseline.
        analysis: Analysis cohort DataFrame containing labeled outputs for the
            monitored period.
        target_column: Column containing observed class labels.
        target_classes: Declared classes used to calculate rates and metrics.

    Returns:
        DataFrame with class rates, realized precision, recall, and ROC AUC for
        each chunk. Returns an empty DataFrame when no labels are available.
    """

    df = pd.concat([reference, analysis], ignore_index=True)

    if target_column not in df.columns:
        return pd.DataFrame(columns=AGGREGATION_COLUMNS)

    rows: list[dict[str, Any]] = []
    grouped = df.groupby(AGGREGATION_COLUMNS, dropna=False)
    for (period, model_version, chunk_id), chunk in grouped:
        chunk = chunk.dropna(subset=[target_column])
        if chunk.empty:
            continue
        target = chunk[target_column].astype(int)
        predicted = chunk[PRED_VALUE_COLUMN].astype(int)
        row = {
            PERIOD_COLUMN: period,
            MODEL_VERSION_COLUMN: model_version,
            CHUNK_COLUMN: chunk_id,
            "realized_precision": float(
                precision_score(
                    y_true=target,
                    y_pred=predicted,
                    labels=list(target_classes),
                    average="binary" if len(target_classes) == 2 else "macro",
                    zero_division=0,
                )
            ),
            "realized_recall": float(
                recall_score(
                    y_true=target,
                    y_pred=predicted,
                    labels=list(target_classes),
                    average="binary" if len(target_classes) == 2 else "macro",
                    zero_division=0,
                )
            ),
            "realized_roc_auc": float("nan"),
        }
        row.update(
            {
                f"observed_class_{value}_rate": float((target == value).mean())
                for value in target_classes
            }
        )
        if len(target_classes) == 2:
            if target.nunique() == 2:
                row["realized_roc_auc"] = float(
                    roc_auc_score(target, chunk["predicted_probability_1"])
                )
        elif set(target) == set(target_classes):
            indicator = np.column_stack([target == value for value in target_classes])
            probabilities = chunk[
                [f"predicted_probability_{value}" for value in target_classes]
            ].to_numpy()
            row["realized_roc_auc"] = float(
                roc_auc_score(
                    y_true=indicator,
                    y_score=probabilities,
                    average="macro",
                )
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _regression_summary(
    reference: pd.DataFrame, analysis: pd.DataFrame, target_column: str
) -> pd.DataFrame:
    """Summarize continuous predictions and available realized losses.

    Args:
        reference: Reference predictions and any realized targets.
        analysis: Analysis predictions and any realized targets.
        target_column: Name of the realized target column.

    Returns:
        Aggregated prediction counts and means, with realized metrics where
        labeled observations are available.
    """
    df = pd.concat([reference, analysis], ignore_index=True)
    summary = (
        df.groupby(["source", *AGGREGATION_COLUMNS], dropna=False)
        .agg(
            prediction_count=(PRED_VALUE_COLUMN, "size"),
            avg_predicted_value=(PRED_VALUE_COLUMN, "mean"),
        )
        .reset_index()
    )
    rows = []
    if target_column in df:
        for keys, chunk in df.groupby(AGGREGATION_COLUMNS, dropna=False):
            labeled = chunk.dropna(subset=[target_column])
            if labeled.empty:
                continue
            actual = labeled[target_column].astype(float)
            predicted = labeled[PRED_VALUE_COLUMN]
            row = dict(zip(AGGREGATION_COLUMNS, keys))
            row["realized_mae"] = mean_absolute_error(y_true=actual, y_pred=predicted)
            row["realized_rmse"] = root_mean_squared_error(
                y_true=actual, y_pred=predicted
            )
            row["realized_r2"] = (
                r2_score(y_true=actual, y_pred=predicted, force_finite=False)
                if len(actual) >= 2 and actual.nunique() > 1
                else np.nan
            )
            rows.append(row)
    return (
        summary.merge(pd.DataFrame(rows), on=AGGREGATION_COLUMNS, how="left")
        if rows
        else summary
    )


def _calculate_version_drift(
    reference: pd.DataFrame,
    analysis: pd.DataFrame,
    errors: pd.DataFrame,
    model_version: int,
    use_case: UseCase,
) -> pd.DataFrame:
    """Run drift monitoring for one model version and merge its alerts.

    Args:
        reference: Reference cohort for the model version.
        analysis: Scored analysis cohort for the model version.
        errors: Prediction error records for the same model version.
        model_version: Model version used to tag the result rows.
        use_case: Feature and classification contract.

    Returns:
        A merged DataFrame containing Confidence-Based Performance Estimation
        metrics and drift alert counts across reconstruction and univariate
        drift calculations for the model version.
    """

    reference = reference.copy()
    analysis = analysis.copy()
    errors = errors.copy()
    for column in use_case.categorical_columns:
        for frame in (reference, analysis, errors):
            frame[column] = frame[column].astype("category")
    monitoring = pd.concat([analysis, errors], ignore_index=True)
    chunker = _AssignedChunker()

    continuous_features = (
        monitoring[list(use_case.feature_columns)]
        .select_dtypes(include=["number"])
        .columns.tolist()
    )

    categorical_features = (
        monitoring[list(use_case.feature_columns)]
        .select_dtypes(include=["category", "object", "str", "string"])
        .columns.tolist()
    )

    alerts = []

    if use_case.task == "regression" and use_case.target_column in reference.columns:
        # NannyML reshapes categorical values after assigning imputed strings.
        with pd.option_context("future.infer_string", False):
            dle = (
                nml.DLE(
                    feature_column_names=list(use_case.feature_columns),
                    y_pred=PRED_VALUE_COLUMN,
                    y_true=use_case.target_column,
                    metrics=["mae", "rmse"],
                    chunker=chunker,
                )
                .fit(reference)
                .estimate(analysis)
            )
        alerts.append(
            _nml_summary(result=dle, model_version=model_version, calculator_name="dle")
        )
    elif (
        use_case.task == "classification"
        and use_case.target_column in reference.columns
    ):
        multiclass = len(use_case.class_labels) > 2
        cbpe_reference, cbpe_analysis = reference.copy(), analysis.copy()
        if multiclass:
            cbpe_reference[use_case.target_column] = cbpe_reference[
                use_case.target_column
            ].astype(str)
            cbpe_reference[PRED_VALUE_COLUMN] = cbpe_reference[
                PRED_VALUE_COLUMN
            ].astype(str)
            cbpe_analysis[PRED_VALUE_COLUMN] = cbpe_analysis[PRED_VALUE_COLUMN].astype(
                str
            )
        cbpe = (
            nml.CBPE(
                problem_type="classification_multiclass"
                if multiclass
                else "classification_binary",
                y_pred_proba=(
                    {
                        str(value): f"predicted_probability_{value}"
                        for value in use_case.class_labels
                    }
                    if multiclass
                    else "predicted_probability_1"
                ),
                y_pred=PRED_VALUE_COLUMN,
                y_true=use_case.target_column,
                metrics=["precision", "recall", "roc_auc"],
                chunker=chunker,
            )
            .fit(cbpe_reference)
            .estimate(cbpe_analysis)
        )
        alerts.append(
            _nml_summary(
                result=cbpe,
                model_version=model_version,
                calculator_name="cbpe",
            )
        )

    reconstruction = (
        nml.DataReconstructionDriftCalculator(
            column_names=list(use_case.feature_columns),
            chunker=chunker,
        )
        .fit(reference)
        .calculate(monitoring)
    )
    alerts.append(
        _drift_alert_summary(
            result=reconstruction,
            model_version=model_version,
            calculator_name="reconstruction_drift",
        )
    )

    # NannyML passes only the feature and timestamp column to its threshold fitter.
    univariate = (
        nml.UnivariateDriftCalculator(
            column_names=list(use_case.feature_columns),
            treat_as_numerical=continuous_features,
            treat_as_categorical=categorical_features,
            timestamp_column_name=CHUNK_COLUMN,
            chunker=chunker,
            continuous_methods=["jensen_shannon"],
            categorical_methods=["jensen_shannon"],
        )
        .fit(reference)
        .calculate(monitoring)
    )
    alerts.append(
        _drift_alert_summary(
            result=univariate,
            model_version=model_version,
            calculator_name="univariate_drift",
        )
    )

    alerts_combined = reduce(
        lambda left, right: pd.merge(
            left,
            right,
            on=AGGREGATION_COLUMNS,
            how="outer",
        ),
        alerts,
    )

    return alerts_combined


def _operational_summary(
    analysis: pd.DataFrame,
    errors: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize request volume and latency for API-sourced chunks.

    Args:
        analysis: Successful prediction records from API-sourced cohorts.
        errors: Failed prediction records from the analysis cohort.

    Returns:
        A DataFrame containing request counts, latency percentiles, and error rate
        for each period, model version, and chunk.
    """

    analysis_grouped = analysis.groupby(AGGREGATION_COLUMNS, dropna=False)
    success_summary = analysis_grouped.agg(
        api_success_count=("latency_ms", "size"),
        prediction_latency_p50_ms=("latency_ms", "median"),
        prediction_latency_p95_ms=("latency_ms", lambda values: values.quantile(0.95)),
    ).reset_index()

    errors_grouped = errors.groupby(AGGREGATION_COLUMNS, dropna=False)
    error_summary = errors_grouped.agg(
        api_error_count=("latency_ms", "size"),
        api_error_latency_p50_ms=("latency_ms", "median"),
        api_error_latency_p95_ms=("latency_ms", lambda values: values.quantile(0.95)),
    ).reset_index()

    api_totals = success_summary.merge(
        error_summary, on=AGGREGATION_COLUMNS, how="outer"
    )
    api_totals["api_success_count"] = (
        api_totals["api_success_count"].fillna(0).astype(int)
    )
    api_totals["api_error_count"] = api_totals["api_error_count"].fillna(0).astype(int)
    api_totals["api_request_count"] = (
        api_totals["api_success_count"] + api_totals["api_error_count"]
    )
    api_totals["api_error_rate"] = api_totals["api_error_count"] / api_totals[
        "api_request_count"
    ].replace(0, pd.NA)
    return api_totals.drop(columns=["api_success_count", "api_error_count"])


def build_monitoring_report(
    reference: pd.DataFrame,
    analysis: pd.DataFrame,
    *,
    use_case: UseCase,
    source_reference: str = "batch",
    source_analysis: str = "api",
    drift: bool = True,
    errors: pd.DataFrame | None = None,
    output_dir: Path | None = None,
    model_version: int | None = None,
) -> MonitoringReport:
    """Build a monitoring report across prediction, performance, and drift KPIs.

    Args:
        reference: Labeled reference cohort containing historical predictions.
        analysis: Scored analysis cohort for the monitored inference period.
        use_case: Explicit input, target, and timestamp contract.
        source_reference: Source of the reference data, either "batch" or "api".
        source_analysis: Source of the analysis data, either "batch" or "api".
        drift: Whether to calculate drift-based alert metrics.
        errors: Optional API prediction error events to include in operational and
            drift monitoring.
        output_dir: Optional directory where the summary CSV should be written.
        model_version: Optional exact model version to include in the report.

    Returns:
        A MonitoringReport summarizing prediction, observed, operational, and drift
        KPIs for every reference and analysis chunk of the common model versions.

    Raises:
        ValueError: If sources or input data are invalid, undated reference
            chunks cannot be formed, or no common model versions exist.
    """

    if source_reference not in {"batch", "api"}:
        raise ValueError("``source_reference`` must be either 'batch' or 'api'.")
    if source_analysis not in {"batch", "api"}:
        raise ValueError("``source_analysis`` must be either 'batch' or 'api'.")

    time_column = use_case.event_time_column

    reference = reference.copy()
    analysis = analysis.copy()
    for frame, name in ((reference, "reference"), (analysis, "analysis")):
        frame.columns = normalize_strings(frame.columns)
        if MODEL_VERSION_COLUMN not in frame:
            raise ValueError(f"{name} data is missing required columns: model_version.")
        frame[MODEL_VERSION_COLUMN] = frame[MODEL_VERSION_COLUMN].astype(int)
    if model_version is not None:
        reference = reference.loc[reference[MODEL_VERSION_COLUMN] == model_version]
        analysis = analysis.loc[analysis[MODEL_VERSION_COLUMN] == model_version]
    reference_versions = set(reference[MODEL_VERSION_COLUMN].unique())
    analysis_versions = set(analysis[MODEL_VERSION_COLUMN].unique())
    versions_common = sorted(reference_versions & analysis_versions)
    if not versions_common:
        raise ValueError(
            "Reference and analysis DFs do not cover common model versions."
        )
    for version in sorted(reference_versions - analysis_versions):
        logger.warning("No analysis cohort for model version %s.", version)
    for version in sorted(analysis_versions - reference_versions):
        logger.warning("No reference cohort for model version %s.", version)
    logger.info("Building report for common model versions %s.", versions_common)
    reference = reference.loc[reference[MODEL_VERSION_COLUMN].isin(versions_common)]
    analysis = analysis.loc[analysis[MODEL_VERSION_COLUMN].isin(versions_common)]

    reference_df = _prepare_validated_df(
        df=reference,
        name="reference",
        source=source_reference,
        use_case=use_case,
        require_predictions=True,
        require_target=True,
        require_features=drift,
    )
    analysis_df = _prepare_validated_df(
        df=analysis,
        name="analysis",
        source=source_analysis,
        use_case=use_case,
        require_predictions=True,
        require_target=False,
        require_features=drift,
    )
    if errors is None or errors.empty:
        errors_init = pd.DataFrame(columns=analysis_df.columns).drop(
            columns=[PERIOD_COLUMN, "source", CHUNK_COLUMN]
        )
    else:
        errors_init = errors.copy()
        errors_init.columns = normalize_strings(errors_init.columns)
        if MODEL_VERSION_COLUMN not in errors_init:
            raise ValueError(
                "analysis errors are missing required column: model_version."
            )
        errors_init[MODEL_VERSION_COLUMN] = errors_init[MODEL_VERSION_COLUMN].astype(
            int
        )
        errors_init = errors_init.loc[
            errors_init[MODEL_VERSION_COLUMN].isin(versions_common)
        ]
    errors_df = _prepare_validated_df(
        df=errors_init,
        name="analysis",
        source=source_analysis,
        use_case=use_case,
        require_predictions=False,
        require_target=False,
        require_features=drift,
    )

    # ref_max = reference_df[time_column].max()
    # ana_min = pd.concat([analysis_df[time_column], errors_df[time_column]]).min()
    # if pd.notna(ref_max) and ana_min <= ref_max:
    #     logger.warning(
    #         "Reference and analysis periods overlap: %s >= %s", ref_max, ana_min
    #     )
    #     logger.warning("Due to overlap, drift analysis will not be executed.")
    #     drift = False

    # To be able to compare monitoring KPIs across analysis and reference period,
    # they are calculated for both, if applicable
    if use_case.task == "regression":
        summary = _regression_summary(reference_df, analysis_df, use_case.target_column)
    elif use_case.task == "classification":
        summary = _base_summary(
            reference=reference_df,
            analysis=analysis_df,
            target_classes=use_case.class_labels,
        )
        actual = _actual_metrics(
            reference=reference_df,
            analysis=analysis_df,
            target_column=use_case.target_column,
            target_classes=use_case.class_labels,
        )
        if not actual.empty:
            summary = summary.merge(actual, on=AGGREGATION_COLUMNS, how="left")

    # Drift analysis separated strictly by model verison.
    # Data from failed prediction attempts should also be considered.
    alert_dfs: list[pd.DataFrame] = []
    if drift:
        for version in versions_common:
            version_reference = reference_df.loc[
                reference_df[MODEL_VERSION_COLUMN] == version
            ]
            version_analysis = analysis_df.loc[
                analysis_df[MODEL_VERSION_COLUMN] == version
            ]
            version_errors = errors_df.loc[errors_df[MODEL_VERSION_COLUMN] == version]
            version_alerts = _calculate_version_drift(
                reference=version_reference,
                analysis=version_analysis,
                errors=version_errors,
                model_version=version,
                use_case=use_case,
            )
            alert_dfs.append(version_alerts)

    # Alerts for different model versions need to be combined and merged
    if alert_dfs:
        alerts = pd.concat(alert_dfs, ignore_index=True, sort=False)
        summary = summary.merge(alerts, on=AGGREGATION_COLUMNS, how="outer")

    api_predictions = []
    if source_reference == "api" and "latency_ms" in reference_df:
        api_predictions.append(reference_df)
    if source_analysis == "api":
        api_predictions.append(analysis_df)
    if api_predictions:
        operational_errors = (
            errors_df
            if source_analysis == "api"
            else pd.DataFrame(columns=[*AGGREGATION_COLUMNS, "latency_ms"])
        )
        operational = _operational_summary(
            analysis=pd.concat(api_predictions, ignore_index=True),
            errors=operational_errors,
        )
        reference_rows = operational[PERIOD_COLUMN] == "reference"
        operational.loc[reference_rows, ["api_request_count", "api_error_rate"]] = pd.NA
        summary = summary.merge(operational, on=AGGREGATION_COLUMNS, how="outer")

    dates = pd.concat([reference_df, analysis_df, errors_df], ignore_index=True)
    dates = dates.groupby(AGGREGATION_COLUMNS, as_index=False)[time_column].first()
    summary = summary.merge(dates, on=AGGREGATION_COLUMNS, how="left")
    summary.loc[
        summary["source"].isna() & (summary[PERIOD_COLUMN] == "analysis"), "source"
    ] = source_analysis
    summary = summary.sort_values(
        [MODEL_VERSION_COLUMN, CHUNK_COLUMN, PERIOD_COLUMN, time_column]
    ).reset_index(drop=True)

    numeric_columns = summary.select_dtypes(include="number").columns
    summary[numeric_columns] = summary[numeric_columns].round(4)

    summary_path = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / f"monitoring_summary_{source_analysis}.csv"
        summary.to_csv(summary_path, index=False, float_format="%.4f")
        logger.info("Monitoring summary written to '%s'.", summary_path)

    return MonitoringReport(summary, summary_path)


def run_monitoring(
    reference_csv: Path,
    *,
    use_case: UseCase,
    analysis_csv: Path | None = None,
    prediction_log: Path | None = None,
    error_log: Path | None = None,
    output_dir: Path | None = None,
    model_version: int | None = None,
    settings: RuntimeSettings | None = None,
) -> MonitoringReport:
    """Load monitoring inputs and generate a report for batch or API predictions.

    Args:
        reference_csv: Path to the labeled reference CSV that defines the baseline
            period for monitoring.
        use_case: Explicit input, target, and timestamp contract.
        analysis_csv: Optional path to a scored batch analysis CSV. Mutually
            exclusive with ``prediction_log``.
        prediction_log: Optional path to an API prediction JSONL log. Mutually
            exclusive with ``analysis_csv``.
        error_log: Optional path to an API error JSONL log. Only valid together
            with ``prediction_log``.
        output_dir: Output directory for the monitoring summary CSV. Defaults to
            the monitoring directory under the runtime data directory.
        model_version: Optional exact model version to include in the report.
        settings: Runtime snapshot used when no output directory is supplied.

    Returns:
        A MonitoringReport summarizing the monitoring results for time periods
        and model versions covered by the provided input data.

    Raises:
        ValueError: If exactly one of ``analysis_csv`` or ``prediction_log`` is
            not provided, or if ``error_log`` is passed without a prediction log.
    """
    if (analysis_csv is None) == (prediction_log is None):
        raise ValueError("Provide exactly one of analysis_csv or prediction_log.")
    if error_log is not None and prediction_log is None:
        raise ValueError("error_log can only be used with prediction_log.")

    report_dir = (
        output_dir
        if output_dir is not None
        else (settings or RuntimeSettings()).data_dir / "monitoring"
    )
    reference = _read_scored_csv(reference_csv)
    if analysis_csv is not None:
        return build_monitoring_report(
            reference=reference,
            analysis=_read_scored_csv(analysis_csv),
            use_case=use_case,
            source_reference="batch",
            source_analysis="batch",
            output_dir=report_dir,
            model_version=model_version,
        )
    else:
        return build_monitoring_report(
            reference=reference,
            analysis=_event_log_to_df(
                path=prediction_log,
                event="prediction",
                use_case=use_case,
            ),
            use_case=use_case,
            source_reference="batch",
            source_analysis="api",
            errors=_event_log_to_df(
                path=error_log,
                event="prediction_error",
                use_case=use_case,
            ),
            output_dir=report_dir,
            model_version=model_version,
        )


def log_monitoring_run(
    report: MonitoringReport,
    *,
    experiment_name: str,
    run_name: str,
    tags: Mapping[str, str],
    tracking_uri: str | None = None,
    settings: RuntimeSettings | None = None,
) -> None:
    """Log a monitoring report artifact and aggregate summary metrics to MLflow.

    Args:
        report: Generated monitoring report.
        experiment_name: MLflow experiment receiving the monitoring run.
        run_name: Name identifying the monitored cohorts and model.
        tags: Cohort, model, and source metadata for the run.
        tracking_uri: Optional MLflow tracking URI.
        settings: Runtime snapshot used for unspecified tracking locations.
    """
    from mlkit.tracking import setup_local_experiment

    settings = settings or RuntimeSettings()
    resolved_tracking_uri = (
        tracking_uri if tracking_uri is not None else settings.mlflow_tracking_uri
    )
    experiment_id = setup_local_experiment(
        experiment_name=experiment_name,
        tracking_uri=resolved_tracking_uri,
        settings=settings,
    )
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name):
        mlflow.set_tags(dict(tags))
        if report.summary_path is not None:
            mlflow.log_artifact(
                local_path=str(report.summary_path),
                artifact_path="monitoring",
            )
