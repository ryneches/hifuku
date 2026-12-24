"""The opt-in test groups: a marked test skips unless pytest names its group.

Each case runs an inner pytest on a small test file, without xdist, so the
cases stay fast and deterministic.
"""
import pytest

pytest_plugins = ["pytester"]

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
    result = inner.runpytest("-p", "no:xdist", "-rs")
    assert _outcomes(result) == {"passed": 1, "skipped": 2}
    result.stdout.fnmatch_lines(["*milestone*--optional=milestone*"])


def test_group_runs_with_its_name(inner):
    result = inner.runpytest("-p", "no:xdist", "--optional=milestone")
    # The test marked with the group and datasets still waits for --datasets.
    assert _outcomes(result) == {"passed": 2, "skipped": 1}


def test_group_runs_with_all(inner):
    result = inner.runpytest("-p", "no:xdist", "--optional=all")
    assert _outcomes(result) == {"passed": 2, "skipped": 1}


def test_group_and_datasets_runs_only_with_both_flags(inner):
    result = inner.runpytest("-p", "no:xdist", "--optional=all", "--datasets")
    assert _outcomes(result) == {"passed": 3}
    result = inner.runpytest("-p", "no:xdist", "--datasets")
    assert _outcomes(result) == {"passed": 1, "skipped": 2}


def _collected_order(inner, *args):
    result = inner.runpytest("-p", "no:xdist", "--collect-only", "-q", *args)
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


def test_unknown_group_beside_all_is_a_usage_error(inner):
    result = inner.runpytest("-p", "no:xdist", "--optional=all,bogus")
    assert result.ret != 0
    result.stderr.fnmatch_lines(["*bogus*"])


def test_unknown_group_is_a_usage_error_listing_the_groups(inner):
    result = inner.runpytest("-p", "no:xdist", "--optional=nosuchgroup")
    assert result.ret != 0
    result.stderr.fnmatch_lines(["*nosuchgroup*"])
    result.stderr.fnmatch_lines(["*milestone*"])
