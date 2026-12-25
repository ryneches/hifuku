"""The opt-in test groups: a marked test skips unless pytest names its group.

Each case runs an inner pytest on a small test file, without xdist, so the
cases stay fast and deterministic.
"""
import json
import os
from pathlib import Path

import pytest

from tests.conftest import OPTIONAL_GROUPS, OPTIONAL_GROUPS_FILE

# Imported here, before any pytester snapshot of sys.modules, so that every
# case pins the choice in the one module object that the inner runs import.
from hifuku.wgsl import likelihood
from hifuku.wgsl.arithmetic import ARITHMETICS

pytest_plugins = ["pytester"]

#: The inner runs load no plugin they do not need.
_PLAIN = ("-p", "no:xdist", "-p", "no:benchmark")

_FILES = '''
import pytest

@pytest.mark.milestone
def test_grouped():
    pass

@pytest.mark.milestone
@pytest.mark.datasets
def test_grouped_and_datasets():
    pass

def test_plain():
    pass
'''


@pytest.fixture
def inner(pytester):
    """An inner project that uses the option and the collection hook of this
    suite, with three tests."""
    pytester.makeconftest(
        "from tests.conftest import (\n"
        "    pytest_addoption, pytest_configure, pytest_collection_modifyitems)\n")
    pytester.makeini("[pytest]\nmarkers =\n    milestone: a group\n    datasets: data\n")
    pytester.makepyfile(test_inner=_FILES)
    return pytester


def _outcomes(result):
    return result.parseoutcomes()


def test_group_skips_by_default_naming_group_and_flag(inner):
    result = inner.runpytest(*_PLAIN, "-rs")
    assert _outcomes(result) == {"passed": 1, "skipped": 2}
    result.stdout.fnmatch_lines(["*milestone*--optional=milestone*"])


def test_group_runs_with_its_name(inner):
    result = inner.runpytest(*_PLAIN, "--optional=milestone")
    # The test marked with the group and datasets still waits for --datasets.
    assert _outcomes(result) == {"passed": 2, "skipped": 1}


def test_group_runs_with_all(inner):
    result = inner.runpytest(*_PLAIN, "--optional=all")
    assert _outcomes(result) == {"passed": 2, "skipped": 1}


def test_group_and_datasets_runs_only_with_both_flags(inner):
    result = inner.runpytest(*_PLAIN, "--optional=all", "--datasets")
    assert _outcomes(result) == {"passed": 3}
    result = inner.runpytest(*_PLAIN, "--datasets")
    assert _outcomes(result) == {"passed": 1, "skipped": 2}


def _collected_order(inner, *args):
    result = inner.runpytest(*_PLAIN, "--collect-only", "-q", *args)
    return [line for line in result.outlines if line.startswith("test_inner.py::")]


def test_a_grouped_test_starts_the_queue_only_when_its_group_is_on(inner, monkeypatch):
    """The grouped test has the largest recorded duration.  With its group
    off, it skips, so it goes after the tests that run; with its group on, it
    comes first."""
    import tests.scheduling
    monkeypatch.setattr(tests.scheduling, "read_durations", lambda: {
        "test_inner.py::test_grouped": 100.0, "test_inner.py::test_plain": 1.0})
    off = _collected_order(inner)
    assert off.index("test_inner.py::test_grouped") > off.index("test_inner.py::test_plain")
    on = _collected_order(inner, "--optional=milestone")
    assert on[0] == "test_inner.py::test_grouped"


@pytest.fixture
def variants(pytester, monkeypatch):
    """An inner project with one test of the fixture ``each_arithmetic``, on a
    device where production chooses the second variant and supports all.

    The choice and the support are pinned in the cache of
    ``choose_arithmetic``, so the inner run needs no device.
    """
    monkeypatch.setitem(likelihood._CHOSEN, "choice", ARITHMETICS[1])
    monkeypatch.setitem(likelihood._CHOSEN, "support",
                        {str(a): "supported" for a in ARITHMETICS})
    pytester.makeconftest(
        "from tests.conftest import (\n"
        "    pytest_addoption, pytest_configure, pytest_collection_modifyitems,\n"
        "    each_arithmetic)\n")
    pytester.makeini("[pytest]\nmarkers =\n    arithmetic_variants: a group\n")
    pytester.makepyfile(test_inner="def test_each(each_arithmetic):\n    pass\n")
    return pytester


def test_only_the_production_variant_runs_by_default(variants):
    result = variants.runpytest(*_PLAIN, "-v")
    assert _outcomes(result) == {"passed": 1, "skipped": len(ARITHMETICS) - 1}
    result.stdout.fnmatch_lines([f"*test_each?{ARITHMETICS[1]}? PASSED*"])


def test_every_variant_runs_with_the_group(variants):
    result = variants.runpytest(*_PLAIN, "--optional=arithmetic_variants")
    assert _outcomes(result) == {"passed": len(ARITHMETICS)}


def test_the_order_does_not_depend_on_the_variant_choice(variants, monkeypatch):
    """Each xdist worker makes the choice on its own device and must collect
    the same order.  A worker whose self-tests fail marks no variant, so the
    marks must not move an item in the queue."""
    import tests.scheduling
    monkeypatch.setattr(tests.scheduling, "read_durations", lambda: {
        f"test_inner.py::test_each[{a}]": 100.0 - k for k, a in enumerate(ARITHMETICS)})
    chosen = _collected_order(variants)

    def fails():
        raise RuntimeError("no float-float variant is supported on this device.")
    monkeypatch.setattr(likelihood, "choose_arithmetic", fails)
    assert _collected_order(variants) == chosen
    assert chosen == [f"test_inner.py::test_each[{a}]" for a in ARITHMETICS]


def test_every_group_is_a_registered_marker(pytester, monkeypatch):
    """The suite registers a marker for each group in the shared list, so a
    project with no marker list of its own runs under --strict-markers.

    The inner pytest runs in its own process: in this process, the markers
    that this suite's configuration registers would be seen by it too.
    """
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(root), str(root / "src")]))
    pytester.makeconftest(
        "from tests.conftest import (\n"
        "    pytest_addoption, pytest_configure, pytest_collection_modifyitems)\n")
    pytester.makepyfile(test_inner="import pytest\n" + "".join(
        f"@pytest.mark.{group}\ndef test_{group}():\n    pass\n"
        for group in OPTIONAL_GROUPS))
    result = pytester.runpytest_subprocess(
        *_PLAIN, "-p", "no:cacheprovider", "--strict-markers", "--optional=all")
    assert _outcomes(result) == {"passed": len(OPTIONAL_GROUPS)}


def test_the_group_list_is_the_file_the_browser_tests_read():
    assert OPTIONAL_GROUPS == json.loads(OPTIONAL_GROUPS_FILE.read_text())
    assert OPTIONAL_GROUPS_FILE.parent.name == "tests"
    assert all(isinstance(d, str) and d for d in OPTIONAL_GROUPS.values())


def test_the_readme_describes_each_group_as_the_list_does():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    rows = {line for line in readme.splitlines() if line.startswith("| `")}
    for name, description in OPTIONAL_GROUPS.items():
        described = description.replace("scripts/bench.py", "`scripts/bench.py`").replace(
            "each_arithmetic", "`each_arithmetic`")
        assert f"| `{name}` | {described} |" in rows, name


def test_unknown_group_beside_all_is_a_usage_error(inner):
    result = inner.runpytest(*_PLAIN, "--optional=all,bogus")
    assert result.ret != 0
    result.stderr.fnmatch_lines(["*bogus*"])


def test_unknown_group_is_a_usage_error_listing_the_groups(inner):
    result = inner.runpytest(*_PLAIN, "--optional=nosuchgroup")
    assert result.ret != 0
    result.stderr.fnmatch_lines(["*nosuchgroup*"])
    result.stderr.fnmatch_lines(["*milestone*"])
