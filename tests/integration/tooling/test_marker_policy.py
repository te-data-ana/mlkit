"""Tests for the shared pytest marker policy."""

import tomllib

import pytest

pytest_plugins = ("pytester",)


@pytest.fixture
def marker_project(
    pytester: pytest.Pytester, pytestconfig: pytest.Config
) -> pytest.Pytester:
    root = pytestconfig.rootpath
    pytester.makeconftest((root / "conftest.py").read_text(encoding="utf-8"))
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    markers = config["tool"]["pytest"]["ini_options"]["markers"]
    pytester.makeini(
        "[pytest]\naddopts = --strict-markers\nmarkers =\n"
        + "\n".join(f"    {marker}" for marker in markers)
    )
    return pytester


@pytest.fixture
def directory_marker_project(
    marker_project: pytest.Pytester, pytestconfig: pytest.Config
) -> pytest.Pytester:
    directories = (
        "tests/unit",
        "tests/integration",
        "tests/e2e",
        "use_cases/tests/unit",
        "use_cases/tests/integration",
    )
    for name in directories:
        directory = marker_project.path / name
        nested = directory / "nested"
        nested.mkdir(parents=True)
        conftest = pytestconfig.rootpath / name / "conftest.py"
        (directory / "conftest.py").write_text(
            conftest.read_text(encoding="utf-8"), encoding="utf-8"
        )
        test_file = f"test_{name.replace('/', '_')}.py"
        (nested / test_file).write_text(
            "import pytest\n\n"
            "def test_default():\n    pass\n\n"
            "@pytest.mark.external\n"
            "def test_external():\n    pass\n",
            encoding="utf-8",
        )
    return marker_project


@pytest.mark.parametrize(
    ("directory", "expression"),
    [
        ("tests/unit", "unit and not usecase and not external"),
        ("tests/integration", "integration and not usecase and not external"),
        ("tests/e2e", "e2e and not usecase and not external"),
        ("use_cases/tests/unit", "unit and usecase and not external"),
        ("use_cases/tests/integration", "integration and usecase and not external"),
    ],
)
def test_directory_marks_apply_to_nested_files(
    directory_marker_project: pytest.Pytester, directory: str, expression: str
) -> None:
    path = f"{directory}/nested/test_{directory.replace('/', '_')}.py"
    result = directory_marker_project.runpytest_subprocess(
        "--collect-only", "-q", path, "-m", expression
    )
    assert result.ret == pytest.ExitCode.OK
    result.stdout.fnmatch_lines([f"*{path}::test_default", "*1/2 tests collected*"])


def test_usecase_selection_covers_both_directories(
    directory_marker_project: pytest.Pytester,
) -> None:
    result = directory_marker_project.runpytest_subprocess(
        "--collect-only", "-q", "tests", "use_cases/tests", "-m", "usecase"
    )
    assert result.ret == pytest.ExitCode.OK
    lines = result.stdout.str().splitlines()
    assert sum("::test_" in line for line in lines) == 4
    assert all(
        line.startswith("use_cases/tests/") for line in lines if "::test_" in line
    )
    result.stdout.fnmatch_lines(["*4/10 tests collected*"])


def test_directory_level_conflict_fails_before_deselection(
    directory_marker_project: pytest.Pytester,
) -> None:
    path = directory_marker_project.path / "tests/unit/nested/test_conflict.py"
    path.write_text(
        "import pytest\n\n@pytest.mark.integration\ndef test_conflict():\n    pass\n",
        encoding="utf-8",
    )
    result = directory_marker_project.runpytest_subprocess(
        "--collect-only", "-q", "tests/unit", "-m", "not unit"
    )
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*test_conflict.py::test_conflict: unit, integration"])


def test_level_marker_can_be_inherited_and_repeated(
    marker_project: pytest.Pytester,
) -> None:
    marker_project.makepyfile(
        """
        import pytest
        pytestmark = [pytest.mark.unit, pytest.mark.usecase]

        class TestUnit:
            def test_inherited(self):
                pass

            @pytest.mark.unit
            def test_repeated(self):
                pass
        """
    )
    result = marker_project.runpytest_subprocess("--collect-only", "-q")
    result.assert_outcomes()
    assert result.ret == pytest.ExitCode.OK
    result.stdout.fnmatch_lines(["*2 tests collected*"])


@pytest.mark.parametrize("level", ["unit", "integration", "e2e"])
def test_each_level_can_be_selected_independently(
    marker_project: pytest.Pytester, level: str
) -> None:
    marker_project.makepyfile(
        """
        import pytest

        @pytest.mark.unit
        @pytest.mark.smoke
        def test_unit():
            pass

        @pytest.mark.integration
        @pytest.mark.slow
        def test_integration():
            pass

        @pytest.mark.integration
        @pytest.mark.external
        def test_live_integration():
            pass

        @pytest.mark.e2e
        @pytest.mark.slow
        def test_e2e():
            pass
        """
    )
    result = marker_project.runpytest_subprocess(
        "--collect-only", "-q", "-m", f"{level} and not external"
    )
    assert result.ret == pytest.ExitCode.OK
    result.stdout.fnmatch_lines([f"*::test_{level}", "*1/4 tests collected*"])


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
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(
        [
            "*Tests must have exactly one level marker*",
            "*::test_missing: no level marker",
        ]
    )


def test_conflicting_levels_fail_before_marker_deselection(
    marker_project: pytest.Pytester,
) -> None:
    marker_project.makepyfile(
        """
        import pytest
        pytestmark = pytest.mark.unit

        @pytest.mark.integration
        def test_unit_and_integration():
            pass

        @pytest.mark.e2e
        def test_unit_and_e2e():
            pass
        """
    )
    result = marker_project.runpytest_subprocess(
        "--collect-only", "-q", "-m", "not unit"
    )
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(
        [
            "*Tests must have exactly one level marker*",
            "*::test_unit_and_integration: unit, integration",
            "*::test_unit_and_e2e: unit, e2e",
        ]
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
