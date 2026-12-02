"""Numba's on-disk cache is filled by one process at a time.

Numba writes each cache file atomically, but not the files of one function, or
of a function and the cached functions it calls, atomically with respect to
each other.  Two processes that fill one cache at once can leave a cache that
crashes every process that loads it (numba issues 10128 and 11016).
"""
import ast
import pathlib
import subprocess
import sys
import textwrap
import time

import pytest

fcntl = pytest.importorskip("fcntl")

_HOLD = textwrap.dedent("""
    import fcntl, sys, time
    with open(sys.argv[1], "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        print("held", flush=True)
        time.sleep(float(sys.argv[2]))
""")

_TRY = textwrap.dedent("""
    import fcntl, sys
    with open(sys.argv[1], "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("busy")
        else:
            print("free")
""")


def _fresh_function():
    """A jitted function that no process has compiled before."""
    from numba import njit
    namespace = {}
    exec(f"def f(x):\n    return x + {time.perf_counter_ns()}\n", namespace)
    return njit(namespace["f"])


def test_importing_hifuku_installs_the_guard():
    import hifuku  # noqa: F401
    from hifuku._numba_cache_lock import installed
    assert installed()


@pytest.fixture
def private_lock(tmp_path, monkeypatch):
    """A lock file of this test's own, so other test workers neither hold it
    nor wait on it."""
    import hifuku._numba_cache_lock as guard
    path = tmp_path / "cache.lock"
    monkeypatch.setattr(guard, "lock_path", lambda: path)
    return path


def test_a_compile_waits_for_a_lock_held_by_another_process(private_lock):
    f = _fresh_function()
    holder = subprocess.Popen([sys.executable, "-c", _HOLD, str(private_lock), "1.0"],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        start = time.perf_counter()
        f(1)
        # A lower bound on elapsed time, which a preemption cannot break.
        assert time.perf_counter() - start >= 0.5
    finally:
        holder.wait(timeout=30)


def test_the_lock_is_free_after_a_compile(private_lock):
    _fresh_function()(2)
    out = subprocess.run([sys.executable, "-c", _TRY, str(private_lock)],
                         capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "free"


def test_at_most_one_cached_function_uses_a_numpy_sorting_template():
    """A tripwire for numba issue 11016.

    Numba names template-generated helpers, such as those of np.sort and
    np.argsort, with a counter that restarts in every process.  Two cached
    functions that use them, compiled by two processes, can carry helpers of
    one name and different code, and a process that loads both runs the wrong
    one.  The file lock does not prevent that.  If this test fails, compile
    the cached functions of the package from one process, or remove the cache
    from all but one of them.
    """
    sorting = ("sort", "argsort", "unique", "lexsort", "searchsorted", "median",
               "partition", "argpartition", "percentile", "quantile")
    users = []
    for path in pathlib.Path(__file__).resolve().parents[1].joinpath(
            "src", "hifuku").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not any("njit" in ast.unparse(d) and "cache=True" in ast.unparse(d)
                       for d in node.decorator_list):
                continue
            calls = {ast.unparse(c.func) for c in ast.walk(node) if isinstance(c, ast.Call)}
            if any(call.split(".")[-1] in sorting for call in calls):
                users.append(f"{path.name}:{node.name}")
    assert len(users) <= 1, users
