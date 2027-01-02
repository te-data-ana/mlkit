"""Register and discover use-case contracts exposed by installed packages."""

from importlib.metadata import entry_points

from mlkit.use_cases.base import UseCase
from mlkit.use_cases.forecasting import ForecastingUseCase

ENTRY_POINT_GROUP = "mlkit.use_cases"
USE_CASES: dict[str, UseCase] = {}
_DISCOVERED = False
FORECAST_ENTRY_POINT_GROUP = "mlkit.forecasting_use_cases"
_FORECAST_CASES: dict[str, ForecastingUseCase] = {}
_FORECAST_DISCOVERED = False


def register_use_case(use_case: UseCase) -> None:
    """Register one use-case contract.

    Args:
        use_case: Contract to register under its name.

    Raises:
        TypeError: If the contract is not a UseCase.
        ValueError: If the name is already registered.
    """
    if not isinstance(use_case, UseCase):
        raise TypeError(
            "Registered use cases must be mlkit.use_cases.UseCase instances."
        )
    if use_case.name in USE_CASES:
        raise ValueError(f"Use case '{use_case.name}' is already registered.")
    USE_CASES[use_case.name] = use_case


def discover_use_cases() -> None:
    """Load use cases exposed by installed packages."""
    global _DISCOVERED
    if _DISCOVERED:
        return

    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        use_case = entry_point.load()
        register_use_case(use_case)
    _DISCOVERED = True


def get_use_case(name: str) -> UseCase:
    """Return a registered use case by its explicit name.

    Args:
        name: Registered use-case name.

    Returns:
        The registered use-case contract.

    Raises:
        ValueError: If no use case is registered under the name.
    """
    discover_use_cases()
    try:
        return USE_CASES[name]
    except KeyError as exc:
        available = ", ".join(sorted(USE_CASES))
        raise ValueError(
            f"Unknown use case '{name}'. Available use cases: {available}."
        ) from exc


def register_forecasting_use_case(use_case: ForecastingUseCase) -> None:
    """Register a forecasting use case under its unique name.

    Args:
        use_case: Forecasting contract to register.

    Raises:
        TypeError: If the contract is not a ForecastingUseCase.
        ValueError: If the name is already registered.
    """
    if not isinstance(use_case, ForecastingUseCase):
        raise TypeError("Expected a ForecastingUseCase.")
    if use_case.name in _FORECAST_CASES:
        raise ValueError(
            f"Forecasting use case {use_case.name!r} is already registered."
        )
    _FORECAST_CASES[use_case.name] = use_case


def get_forecasting_use_case(name: str) -> ForecastingUseCase:
    """Discover and retrieve a registered forecasting use case.

    Args:
        name: Registered forecasting use-case name.

    Returns:
        The registered forecasting contract.

    Raises:
        ValueError: If no forecasting use case has the name.
    """
    global _FORECAST_DISCOVERED
    if not _FORECAST_DISCOVERED:
        for entry_point in entry_points(group=FORECAST_ENTRY_POINT_GROUP):
            register_forecasting_use_case(entry_point.load())
        _FORECAST_DISCOVERED = True
    try:
        return _FORECAST_CASES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown forecasting use case {name!r}.") from exc
