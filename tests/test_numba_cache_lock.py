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


#: A module of two cached functions, the first of which calls the second.  The
#: constant makes the code new to every cache.
_CACHED_MODULE = textwrap.dedent("""
    from numba import njit

    @njit(cache=True)
    def inner(x):
        return x * 3 + {stamp}

    @njit(cache=True)
    def outer(x):
        total = 0
        for i in range(x):
            total += inner(i)
        return total
""")

#: One cold process: import hifuku and the module, wait for the start signal
#: on stdin, call the cached function, and report whether it wrote the cache.
_FILL = textwrap.dedent("""
    import importlib.util, sys
    import hifuku
    spec = importlib.util.spec_from_file_location("cached_module", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    print("ready", flush=True)
    sys.stdin.readline()
    module.outer(10)
    wrote = sum(module.outer.stats.cache_misses.values()) > 0
    print("wrote" if wrote else "loaded", flush=True)
""")


def _fresh_function():
    """A jitted function without a disk cache that no process has compiled."""
    from numba import njit
    namespace = {}
    exec(f"def f(x):\n    return x + {time.perf_counter_ns()}\n", namespace)
    return njit(namespace["f"])


def _cached_module_file(directory):
    """Write a module of cached functions that no cache holds yet."""
    path = directory / f"cached_{time.perf_counter_ns()}.py"
    path.write_text(_CACHED_MODULE.format(stamp=time.perf_counter_ns()))
    return path


@pytest.fixture
def cached_module(tmp_path, monkeypatch):
    """A module of cached functions that no process has compiled.

    The module is in ``sys.modules`` until the test ends, because Numba finds
    the module of a cached function by its name.
    """
    import importlib.util
    path = _cached_module_file(tmp_path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _hold(path, seconds):
    """Start a process that holds the lock at ``path``, and wait until it does."""
    holder = subprocess.Popen([sys.executable, "-c", _HOLD, str(path), str(seconds)],
                              stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "held"
    return holder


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


@pytest.fixture
def held_lock(private_lock):
    """The private lock, held by another process until the test ends."""
    holder = _hold(private_lock, 120)
    yield holder
    holder.kill()
    holder.wait(timeout=30)


def test_a_cached_compile_waits_for_a_lock_held_by_another_process(
        private_lock, cached_module):
    holder = _hold(private_lock, 1.0)
    try:
        start = time.perf_counter()
        cached_module.outer(1)
        # A lower bound on elapsed time, which a preemption cannot break.
        assert time.perf_counter() - start >= 0.5
    finally:
        holder.wait(timeout=30)


def test_the_lock_is_free_after_a_cached_compile(private_lock, cached_module):
    cached_module.outer(2)
    out = subprocess.run([sys.executable, "-c", _TRY, str(private_lock)],
                         capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "free"


def test_an_uncached_compile_does_not_take_the_lock(held_lock):
    """The compile ends while another process still holds the lock."""
    _fresh_function()(3)
    assert held_lock.poll() is None


def test_a_new_caller_of_a_compiled_cached_function_does_not_take_the_lock(
        private_lock, cached_module):
    """Numba asks the cached callee to compile each time it types a caller.
    A callee that this process has compiled already does not take the lock."""
    from numba import njit
    inner = cached_module.inner
    inner(1)
    holder = _hold(private_lock, 120)
    try:
        namespace = {"inner": inner}
        exec(f"def caller(x):\n    return inner(x) + {time.perf_counter_ns()}\n",
             namespace)
        njit(namespace["caller"])(2)
        assert holder.poll() is None
    finally:
        holder.kill()
        holder.wait(timeout=30)


def test_a_cuda_compile_does_not_take_the_lock(held_lock):
    """No CUDA kernel has a disk cache, so a kernel compile does not wait."""
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("CUDA required")
    import numpy as np
    namespace = {"cuda": cuda}
    exec(f"def k(out):\n    out[0] = {time.perf_counter_ns() % 1000}\n", namespace)
    kernel = cuda.jit(namespace["k"])
    out = cuda.to_device(np.zeros(1, dtype=np.int64))
    kernel[1, 1](out)
    cuda.synchronize()
    assert held_lock.poll() is None


def test_one_of_several_cold_processes_writes_the_cache(tmp_path):
    """Processes that start together on an empty cache take turns: one
    compiles and writes, and the others load what it wrote."""
    import os
    n_processes = 4
    path = _cached_module_file(tmp_path)
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cache"))
    procs = [subprocess.Popen([sys.executable, "-c", _FILL, str(path)], env=env,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
             for _ in range(n_processes)]
    try:
        for p in procs:
            assert p.stdout.readline().strip() == "ready"
        for p in procs:
            p.stdin.write("start\n")
            p.stdin.flush()
        results = [p.stdout.readline().strip() for p in procs]
    finally:
        for p in procs:
            p.kill()
            p.wait(timeout=30)
    assert sorted(results) == ["loaded"] * (n_processes - 1) + ["wrote"], results


#: One process: import hifuku, forget every hifuku module, import hifuku
#: again, then compile a cached function that no cache holds yet.
_REIMPORT = textwrap.dedent("""
    import importlib.util, sys
    import hifuku
    for name in [n for n in sys.modules if n == "hifuku" or n.startswith("hifuku.")]:
        del sys.modules[name]
    import hifuku
    spec = importlib.util.spec_from_file_location("cached_module", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.outer(10)
    print("compiled", flush=True)
""")


def test_a_second_import_of_hifuku_does_not_wrap_the_compile_again(tmp_path):
    """A module that imports hifuku again, after it forgot the package, must
    not wrap the compile method a second time.  Two wrappers each take the
    file lock, and the second flock of one process on a new open file waits
    for ever."""
    import os
    path = _cached_module_file(tmp_path)
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "cache"))
    done = subprocess.run([sys.executable, "-c", _REIMPORT, str(path)], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "compiled"


def test_only_the_cpu_dispatcher_uses_the_disk_cache():
    """A tripwire for the scope of the file lock.

    The lock covers the compiles of CPU functions that use the disk cache.  A
    CUDA kernel (``cuda.jit``), a ufunc (``vectorize``, ``guvectorize``) and a
    C callback (``cfunc``) load from the cache outside that dispatcher, so the
    lock does not cover them.  If this test fails, extend the lock to the
    dispatcher of the new call.  The test finds a ``cache`` keyword, or a
    ``**`` argument that could hold one, in a decorator or in a direct call.
    """
    bypass = ("jit", "vectorize", "guvectorize", "cfunc")
    users = []
    for path in pathlib.Path(__file__).resolve().parents[1].joinpath(
            "src", "hifuku").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            if name.split(".")[-1] not in bypass:
                continue
            if name.split(".")[-1] == "jit" and "cuda" not in name:
                continue
            if any(k.arg in ("cache", None) for k in node.keywords):
                users.append(f"{path.name}:{node.lineno}:{name}")
    assert users == []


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
