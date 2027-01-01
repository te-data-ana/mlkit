"""Smoke tests for the bundled use-case entry-point groups."""

from collections.abc import Callable
from importlib.metadata import entry_points

import pytest

from mlkit.forecasting.preparation import get_uci_forecasting_preparation
from mlkit.use_cases import get_forecasting_use_case, get_use_case

ENTRY_POINT_GROUPS = (
    pytest.param(
        "mlkit.use_cases",
        (
            "bikerent",
            "churn",
            "concrete",
            "diabetes",
            "iot_network",
            "mushroom",
            "news_pop",
            "parkinsons",
            "phishing",
            "productivity",
            "students",
            "winequal",
        ),
        get_use_case,
        "name",
        id="tabular",
    ),
    pytest.param(
        "mlkit.forecasting_use_cases",
        ("b_demand", "energy", "power_cons", "traffic"),
        get_forecasting_use_case,
        "name",
        id="forecasting",
    ),
    pytest.param(
        "mlkit.uci_forecasting_preparations",
        ("b_demand", "energy", "power_cons", "traffic"),
        get_uci_forecasting_preparation,
        "use_case",
        id="forecasting-preparations",
    ),
)


@pytest.mark.parametrize(
    ("group", "expected_names", "lookup", "name_attribute"), ENTRY_POINT_GROUPS
)
def test_bundled_entry_points_are_discoverable(
    group: str,
    expected_names: tuple[str, ...],
    lookup: Callable[[str], object],
    name_attribute: str,
) -> None:
    bundled_names = {
        point.name
        for point in entry_points(group=group)
        if point.dist is not None and point.dist.name == "mlkit-use-cases"
    }
    assert bundled_names == set(expected_names)

    for name in expected_names:
        assert getattr(lookup(name), name_attribute) == name
