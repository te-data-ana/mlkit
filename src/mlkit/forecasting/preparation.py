"""Specify and discover how UCI snapshots become forecasting history."""

from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Literal


@dataclass(frozen=True)
class UCIForecastingPreparation:
    """Defines how an aligned UCI snapshot becomes forecasting history.

    All source column names refer to normalized UCI names. Target and feature
    mappings associate source names with output series IDs and feature names.

    Args:
        use_case: Name of the associated forecasting contract.
        time_column: Normalized source timestamp column.
        time_format: Explicit source timestamp format.
        target_series: Source target names mapped to stable series IDs.
        dynamic_features: Source feature names mapped to forecast feature names.
        include_other: Original UCI Other-role names to fetch as features.
        duplicates: Reject duplicate keys, drop exact selected rows, or aggregate.
        feature_aggregation: Aggregation rule for each dynamic feature.
        grid_origin: Timezone-naive origin of the expected sampling grid.
        hour_column: Optional integer hour-of-day column added to the date.
        target_source: Snapshot table containing the configured target columns.
        target_feature_columns: Dynamic source columns selected from UCI targets.
        categorical_features: Source categories mapped to indicator names, or
            None for a reference category.

    Raises:
        ValueError: If the specification is ambiguous or invalid.
    """

    use_case: str
    time_column: str
    time_format: str
    target_series: dict[str, str]
    dynamic_features: dict[str, str] = field(default_factory=dict)
    include_other: tuple[str, ...] = ()
    duplicates: Literal["reject", "exact", "aggregate"] = "reject"
    feature_aggregation: dict[str, Literal["mean", "first"]] = field(
        default_factory=dict
    )
    grid_origin: str = "1970-01-01"
    hour_column: str | None = None
    target_source: Literal["targets", "features"] = "targets"
    target_feature_columns: tuple[str, ...] = ()
    categorical_features: dict[str, dict[str, str | None]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject ambiguous or unsupported preparation specifications."""
        names = [self.use_case, self.time_column, self.time_format, self.grid_origin]
        names.extend(self.target_series)
        names.extend(self.target_series.values())
        names.extend(self.dynamic_features)
        names.extend(self.dynamic_features.values())
        names.extend(self.include_other)
        names.extend(self.target_feature_columns)
        if self.hour_column is not None:
            names.append(self.hour_column)
        for source, mapping in self.categorical_features.items():
            names.append(source)
            names.extend(mapping)
            names.extend(value for value in mapping.values() if value is not None)
        if any(not isinstance(value, str) or not value.strip() for value in names):
            raise ValueError("Preparation names and timestamp format must be nonempty.")
        if not self.target_series or len(set(self.target_series.values())) != len(
            self.target_series
        ):
            raise ValueError("Target mappings require distinct nonempty series IDs.")
        indicators = [
            value
            for mapping in self.categorical_features.values()
            for value in mapping.values()
            if value is not None
        ]
        outputs = [*self.dynamic_features.values(), *indicators]
        if len(set(outputs)) != len(outputs):
            raise ValueError("Dynamic feature output names must be distinct.")
        if any(
            not mapping or not any(mapping.values())
            for mapping in self.categorical_features.values()
        ):
            raise ValueError("Categorical features require categories and indicators.")
        sources = set(self.dynamic_features) | set(self.categorical_features)
        if set(self.dynamic_features) & set(self.categorical_features):
            raise ValueError("Dynamic feature sources must be distinct.")
        if len(set(self.target_feature_columns)) != len(
            self.target_feature_columns
        ) or not set(self.target_feature_columns).issubset(sources):
            raise ValueError("Target feature columns must be distinct dynamic sources.")
        if self.time_column in sources or self.hour_column in sources:
            raise ValueError(
                "Timestamp and dynamic feature source columns must differ."
            )
        if self.hour_column == self.time_column:
            raise ValueError("Date and hour source columns must differ.")
        if len(set(self.include_other)) != len(self.include_other):
            raise ValueError("UCI Other columns must be distinct.")
        if self.target_source not in ("targets", "features"):
            raise ValueError("Target source must be 'targets' or 'features'.")
        if self.target_source == "features" and set(self.target_series).intersection(
            (self.time_column, self.hour_column, *sources)
        ):
            raise ValueError("Target sources must differ from timestamp and features.")
        if self.target_source == "targets" and set(self.target_series).intersection(
            self.target_feature_columns
        ):
            raise ValueError("Target sources must differ from timestamp and features.")
        if self.duplicates not in ("reject", "exact", "aggregate"):
            raise ValueError("Unknown duplicate policy.")
        if self.duplicates == "aggregate":
            if set(self.feature_aggregation) != set(outputs):
                raise ValueError("Every dynamic feature requires an aggregation rule.")
            if any(
                rule not in ("mean", "first")
                for rule in self.feature_aggregation.values()
            ):
                raise ValueError("Unknown dynamic feature aggregation rule.")
        elif self.feature_aggregation:
            raise ValueError("Feature aggregation requires the aggregate policy.")


ENTRY_POINT_GROUP = "mlkit.uci_forecasting_preparations"


def get_uci_forecasting_preparation(name: str) -> UCIForecastingPreparation:
    """Load the unique registered UCI preparation specification for a use case.

    Args:
        name: Forecasting use-case name and entry-point name.

    Returns:
        The registered preparation specification.

    Raises:
        ValueError: If the entry point is missing, duplicated or invalid.
    """
    matches = [
        entry_point
        for entry_point in entry_points(group=ENTRY_POINT_GROUP)
        if entry_point.name == name
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one UCI preparation specification for {name!r}.")
    spec = matches[0].load()
    if not isinstance(spec, UCIForecastingPreparation) or spec.use_case != name:
        raise ValueError(f"Invalid UCI preparation specification for {name!r}.")
    return spec
