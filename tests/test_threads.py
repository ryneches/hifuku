"""The CPU thread limit applies to both BLAS and Numba.

The tests that need a fresh process, to see what ``import hifuku`` does or
what the default is, start one.  The others change the limit in the test
process and put back the count that was in force before.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numba
import numpy as np
import pytest
from threadpoolctl import threadpool_info

import hifuku
from hifuku.constants import THREADS_VARIABLE
from hifuku.threads import available_cpus

pytest_plugins = ["pytester"]

_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _python(code: str, **env: str) -> str:
    """Run ``code`` in a fresh interpreter and return what it prints.

    ``HIFUKU_THREADS`` is removed from the environment, then ``env`` is
    added, so the result does not depend on how the suite was started.
    """
    environment = {k: v for k, v in os.environ.items() if k != THREADS_VARIABLE}
    environment["PYTHONPATH"] = os.pathsep.join(
        [_SRC, environment.get("PYTHONPATH", "")])
    environment.update(env)
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          env=environment, capture_output=True, text=True,
                          check=True)
    return done.stdout.strip()


def _blas_threads() -> set[int]:
    return {lib["num_threads"] for lib in threadpool_info()
            if lib["user_api"] == "blas"}


def _blas_limited_to(n: int) -> set[int]:
    """The BLAS thread counts that a limit of ``n`` gives.

    threadpoolctl controls OpenBLAS, MKL and BLIS.  It has no controller for
    Apple Accelerate, which the NumPy and SciPy wheels for Apple silicon
    use, and it then reports no BLAS library.  hifuku cannot limit such a
    BLAS, and the set is empty.
    """
    return {n} if _blas_threads() else set()


@pytest.fixture
def restore_threads():
    """Put back the thread count that was in force before the test."""
    before = hifuku.get_threads()
    yield
    hifuku.set_threads(before)


needs_two = pytest.mark.skipif(numba.config.NUMBA_NUM_THREADS < 2,
                               reason="Numba has fewer than two threads here")


def test_the_default_is_every_available_cpu():
    got = _python("""
        import hifuku
        from hifuku.threads import available_cpus
        print(hifuku.get_threads(), available_cpus())
    """)
    threads, cpus = got.split()
    assert threads == cpus


@needs_two
def test_set_threads_limits_numba_and_blas(restore_threads):
    assert hifuku.set_threads(2) == 2
    assert hifuku.get_threads() == 2
    assert numba.get_num_threads() == 2
    assert _blas_threads() == _blas_limited_to(2)


@needs_two
def test_none_restores_every_available_cpu(restore_threads):
    hifuku.set_threads(1)
    want = min(available_cpus(), numba.config.NUMBA_NUM_THREADS)
    assert hifuku.set_threads(None) == want
    assert numba.get_num_threads() == want


def test_the_environment_variable_applies_at_import():
    got = _python("""
        import hifuku, numba
        from threadpoolctl import threadpool_info
        blas = {l["num_threads"] for l in threadpool_info()
                if l["user_api"] == "blas"}
        print(hifuku.get_threads(), numba.get_num_threads(), sorted(blas))
    """, **{THREADS_VARIABLE: "1"})
    assert got == f"1 1 {sorted(_blas_limited_to(1))}"


def test_the_environment_variable_reaches_accelerate():
    """Apple Accelerate reads VECLIB_MAXIMUM_THREADS once, when NumPy loads
    it.  The import of hifuku sets that variable before NumPy loads."""
    got = _python("""
        import os
        import hifuku
        print(os.environ.get("VECLIB_MAXIMUM_THREADS"))
    """, **{THREADS_VARIABLE: "3"})
    assert got == "3"


def test_a_given_accelerate_count_is_kept():
    got = _python("""
        import os
        import hifuku
        print(os.environ["VECLIB_MAXIMUM_THREADS"])
    """, **{THREADS_VARIABLE: "3", "VECLIB_MAXIMUM_THREADS": "2"})
    assert got == "2"


@needs_two
def test_the_command_line_flag_applies():
    got = _python("""
        import contextlib, io
        import hifuku
        from hifuku.cli import main
        with contextlib.redirect_stdout(io.StringIO()):
            main(["info", "--threads", "2"])
        print(hifuku.get_threads())
    """)
    assert got == "2"


@pytest.mark.parametrize("n", [0, -1])
def test_fewer_than_one_thread_is_refused(n):
    with pytest.raises(ValueError, match="at least 1"):
        hifuku.set_threads(n)


def test_more_threads_than_numba_has_are_capped(restore_threads):
    most = numba.config.NUMBA_NUM_THREADS
    with pytest.warns(UserWarning, match=str(most)):
        assert hifuku.set_threads(most + 1) == most


def test_an_unreadable_environment_variable_is_refused():
    with pytest.raises(subprocess.CalledProcessError) as caught:
        _python("import hifuku", **{THREADS_VARIABLE: "many"})
    assert THREADS_VARIABLE in caught.value.stderr


@needs_two
def test_a_new_thread_starts_with_the_full_numba_pool(restore_threads):
    """The Numba limit applies to the calling thread only.  BLAS is limited
    for the whole process."""
    import threading
    hifuku.set_threads(1)
    seen = {}

    def report():
        seen["numba"] = numba.get_num_threads()
        seen["blas"] = _blas_threads()
    worker = threading.Thread(target=report)
    worker.start()
    worker.join()
    assert seen == {"numba": numba.config.NUMBA_NUM_THREADS,
                    "blas": _blas_limited_to(1)}


_WORKER_TEST = """
import hifuku

def test_runs_on_one_thread():
    assert hifuku.get_threads() == 1
"""


def test_the_suite_runs_this_worker_on_one_thread():
    """The suite's own conftest applies the limit in the worker that runs
    this test.  test_an_xdist_worker_runs_on_one_thread checks the limit
    itself on a minimal conftest."""
    if not os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.skip("not run by an xdist worker")
    assert hifuku.get_threads() == 1


#: A conftest that applies the thread limit of the suite's conftest and
#: nothing else.  The suite's conftest also probes the WebGPU device for its
#: report header and orders the tests, which costs seconds in each worker.
_LIMIT_ONLY_CONFTEST = """
from tests.conftest import _limit_threads


def pytest_configure(config):
    _limit_threads(config)
"""


@needs_two
def test_an_xdist_worker_runs_on_one_thread(pytester, monkeypatch):
    pytester.makeconftest(_LIMIT_ONLY_CONFTEST)
    pytester.makepyfile(test_worker=_WORKER_TEST)
    root = str(Path(__file__).resolve().parents[1])
    monkeypatch.delenv(THREADS_VARIABLE, raising=False)
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([_SRC, root, os.environ.get("PYTHONPATH", "")]))
    result = pytester.runpytest_subprocess(
        "-n", "2", "-p", "no:cacheprovider", "-p", "no:benchmark")
    result.assert_outcomes(passed=1)


@needs_two
def test_a_small_quartet_sample_gives_back_the_limit(restore_threads):
    """The quartet metric runs a small sample on one thread, then restores
    the count that was in force, which is the limit and not every CPU."""
    from hifuku.metric import QuartetMetric, QuartetSample
    from hifuku.taxa import TaxonTable
    from tests.test_quartet_metric import make_tree

    rng = np.random.default_rng(0)
    table = TaxonTable()
    trees = [make_tree(12, rng, table) for _ in range(4)]
    metric = QuartetMetric(k=9.0).with_sample(
        QuartetSample(trees[0].global_leaf_indices, n=50))
    anchors = metric.anchor_table(trees[:3])
    hifuku.set_threads(2)
    metric.anchor_distances(trees[3], anchors)
    assert numba.get_num_threads() == 2
    assert hifuku.get_threads() == 2
