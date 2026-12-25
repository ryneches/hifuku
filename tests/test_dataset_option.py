"""The tests of the example data run only when pytest is given --datasets.

The example data are surveys distributed with hifuku, not part of it: the
synthetic three-gene survey and the NCLDV surveys.  Their tests check that the
files are intact and that this commit reads and writes them.  The surveys take
more than a few minutes to make again, so the default suite skips these tests,
and CI and the release procedure run them.
"""
from pathlib import Path

pytest_plugins = ["pytester"]

_CONFTEST = Path(__file__).with_name("conftest.py")

_TESTS = """
import pytest

@pytest.mark.datasets
def test_reads_a_dataset():
    pass

def test_reads_nothing():
    pass
"""


#: The nested runs load no plugin they do not need.
_PLAIN = ("-p", "no:xdist", "-p", "no:cacheprovider", "-p", "no:benchmark")


def _setup(pytester):
    pytester.makeconftest(_CONFTEST.read_text(encoding="utf-8"))
    # The conftest reads the list of optional groups from beside itself.
    groups = _CONFTEST.with_name("optional_groups.json")
    pytester.makefile(".json", optional_groups=groups.read_text(encoding="utf-8"))
    pytester.makeini("[pytest]\nmarkers =\n    datasets: a test marker\n")
    pytester.makepyfile(test_marked=_TESTS)


def test_a_dataset_test_is_skipped_by_default(pytester):
    _setup(pytester)
    result = pytester.runpytest(*_PLAIN)
    result.assert_outcomes(passed=1, skipped=1)


def test_a_dataset_test_runs_with_the_option(pytester):
    _setup(pytester)
    result = pytester.runpytest(*_PLAIN, "--datasets")
    result.assert_outcomes(passed=2)
