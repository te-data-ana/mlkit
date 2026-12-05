"""Tests for the shared pytest marker policy."""

from pathlib import Path

import pytest

pytest_plugins = ("pytester",)

pytestmark = pytest.mark.integration


@pytest.fixture
def marker_project(pytester: pytest.Pytester) -> pytest.Pytester:
    policy = Path(__file__).resolve().parents[1] / "conftest.py"
    pytester.makeconftest(policy.read_text(encoding="utf-8"))
    pytester.makeini(
        """
        [pytest]
        addopts = --strict-markers
        markers =
            unit: isolated tests
            integration: integration tests
            usecase: use-case tests
        """
    )
    return pytester


def test_isolation_markers_can_be_inherited_and_combined(
    marker_project: pytest.Pytester,
) -> None:
    marker_project.makepyfile(
        """
        import pytest
        pytestmark = [pytest.mark.unit, pytest.mark.usecase]

        def test_unit():
            pass

        @pytest.mark.integration
        def test_both():
            pass
        """
    )
    result = marker_project.runpytest_subprocess("--collect-only", "-q")
    result.assert_outcomes()
    assert result.ret == pytest.ExitCode.OK
    result.stdout.fnmatch_lines(["*2 tests collected*"])


def test_unmarked_tests_fail_before_marker_deselection(
    marker_project: pytest.Pytester,
) -> None:
    marker_project.makepyfile(
        """
        import pytest

        @pytest.mark.unit
        def test_marked():
            pass

        def test_missing():
            pass
        """
    )
    result = marker_project.runpytest_subprocess("--collect-only", "-q", "-m", "unit")
    assert result.ret != pytest.ExitCode.OK
    result.stderr.fnmatch_lines(
        ["*Tests must have a unit or integration marker:*", "*::test_missing*"]
    )


@pytest.mark.parametrize("root", ["tests", "use_cases/tests"])
def test_unmarked_tests_fail_for_each_test_root(
    marker_project: pytest.Pytester, root: str
) -> None:
    directory = marker_project.path / root
    directory.mkdir(parents=True)
    (directory / "test_missing.py").write_text(
        "def test_missing():\n    pass\n", encoding="utf-8"
    )
    result = marker_project.runpytest_subprocess("--collect-only", "-q", root)
    assert result.ret != pytest.ExitCode.OK
    result.stderr.fnmatch_lines([f"*{root}/test_missing.py::test_missing*"])


def test_unknown_marker_is_rejected(marker_project: pytest.Pytester) -> None:
    marker_project.makepyfile(
        """
        import pytest

        @pytest.mark.unit
        @pytest.mark.unitt
        def test_typo():
            pass
        """
    )
    result = marker_project.runpytest_subprocess("--collect-only", "-q")
    assert result.ret != pytest.ExitCode.OK
    result.stdout.fnmatch_lines(["*unitt*not found in `markers` configuration option*"])
