"""The order in which the suite hands tests to its workers, and the fixtures
that a whole run builds once.

The suite runs under pytest-xdist with ``--dist worksteal``.  That scheduler
gives each worker a contiguous run of the collected items, worker ``i`` getting
``remaining // (workers - i)`` of those not yet given, and a worker that runs
out takes the second half of the longest remaining queue.  It steals by count,
not by time, and never takes the test that a worker runs nor the one after it.
:func:`longest_first` orders the items so that each worker's run starts with
one of the longest tests, and stealing then moves the short tests at the tails.

A test distributed this way can run on any worker, so a module-scoped fixture
is built once by each worker that runs one of its tests.  :func:`shared_folder`
and :func:`shared_object` build a costly result once per suite run instead:
the first worker builds it under a file lock in the temporary folder that all
workers of the run share, and the others read it.  This is the pattern of the
pytest-xdist documentation, with ``fcntl.flock`` as the lock, so it needs no
package beyond the standard library.  On a system without ``fcntl``, each
process builds its own result.
"""
from __future__ import annotations

import contextlib
import json
import os
import pickle
import shutil
import warnings
from collections.abc import Callable, Collection, Sequence
from pathlib import Path

try:
    import fcntl
except ImportError:          # Windows
    fcntl = None

#: The recorded duration of each test, in seconds, written by
#: ``scripts/test_costs.py --write-durations``.
DURATIONS_FILE = Path(__file__).with_name("durations.json")


def read_durations(path: Path = DURATIONS_FILE) -> dict[str, float]:
    """Return the recorded seconds of each test, or nothing if no file.

    A file that is not a JSON object of numbers, for example one with merge
    conflict markers, gives a warning and nothing, so the run keeps the
    collection order instead of stopping.
    """
    try:
        durations = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        warnings.warn(f"{path} is not valid JSON ({exc}); the tests run in "
                      f"collection order", UserWarning, stacklevel=2)
        return {}
    if not isinstance(durations, dict) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            for v in durations.values()):
        warnings.warn(f"{path} is not an object that maps test ids to seconds; "
                      f"the tests run in collection order", UserWarning, stacklevel=2)
        return {}
    return durations


def _groups(nodeid: str) -> list[str]:
    """The module and classes that hold a test, outermost first."""
    name = nodeid.partition("[")[0]
    parts = name.split("::")
    return ["::".join(parts[:i]) for i in range(1, len(parts))]


def _queue_sizes(count: int, workers: int) -> list[int]:
    """The length of the run of the queue that each worker gets first."""
    sizes, remaining = [], count
    for i in range(workers):
        size = remaining // (workers - i)
        sizes.append(size)
        remaining -= size
    return sizes


def longest_first(nodeids: Sequence[str], seconds: dict[str, float],
                  workers: int = 1, last: Collection[int] = ()) -> list[int]:
    """Return the positions of ``nodeids`` in the order to queue them.

    The recorded tests come first.  Among them, each module, each class in a
    module, and each test in a class runs in descending order of its longest
    recorded test, so that the tests of one module or class stay next to each
    other and a module- or class-scoped fixture serves them in one setup.
    Equal durations keep the collection order.  The tests that ``seconds``
    does not name follow, in collection order.  The positions in ``last``,
    for example tests that will skip, come after all of these, in collection
    order, whatever their recorded duration.

    For ``workers`` above one, the ``workers`` longest tests, each by its own
    duration, start the runs of the queue that the work-stealing scheduler
    gives each worker, one test for each run.  The other tests, in the order
    above, are dealt in turn to the runs after them.  The tests of one module
    thus stay in sequence within each run, and a worker builds a module
    fixture at most once.
    """
    last = set(last)
    recorded = [i for i, nodeid in enumerate(nodeids)
                if nodeid in seconds and i not in last]
    absent = ([i for i, nodeid in enumerate(nodeids)
               if nodeid not in seconds and i not in last] + sorted(last))
    longest: dict[str, float] = {}
    for i in recorded:
        for group in _groups(nodeids[i]):
            longest[group] = max(longest.get(group, 0.0), seconds[nodeids[i]])

    # Groups of equal duration must not interleave, so the key also holds the
    # first position of each group; the stable sort keeps equal tests in order.
    first: dict[str, int] = {}
    for i in recorded:
        for group in _groups(nodeids[i]):
            first.setdefault(group, i)

    def key(i: int) -> list[float]:
        nodeid = nodeids[i]
        out: list[float] = []
        for group in _groups(nodeid):
            out += [-longest[group], first[group]]
        return out + [-seconds[nodeid]]

    grouped = sorted(recorded, key=key)
    if workers <= 1:
        return grouped + absent
    heads = sorted(recorded, key=lambda i: -seconds[nodeids[i]])[:workers]
    chosen = set(heads)
    order = heads + [i for i in grouped if i not in chosen] + absent
    sizes = _queue_sizes(len(order), workers)
    runs: list[list[int]] = [[] for _ in range(workers)]
    position = 0
    while position < len(order):
        for run, size in zip(runs, sizes):
            if len(run) < size and position < len(order):
                run.append(order[position])
                position += 1
    return [i for run in runs for i in run]


def _shared_root(tmp_path_factory) -> Path:
    """The folder that every process of this suite run can reach.

    An xdist worker's temporary folder lies in a folder of the run, which no
    other run uses.  A lone process, or a system without a file lock, uses its
    own temporary folder.
    """
    base = tmp_path_factory.getbasetemp()
    if fcntl is not None and os.environ.get("PYTEST_XDIST_WORKER"):
        base = base.parent
    root = base / "shared-fixtures"
    root.mkdir(exist_ok=True)
    return root


@contextlib.contextmanager
def _locked(path: Path):
    """Hold an exclusive lock on the file ``path`` for the ``with`` block.

    Without ``fcntl`` there is no lock, and :func:`_shared_root` then gives
    each process a folder of its own.
    """
    if fcntl is None:
        yield
        return
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def shared_folder(tmp_path_factory, key: str,
                  build: Callable[[Path], object]) -> Path:
    """Return a folder that ``build`` filled once in this suite run.

    ``build`` receives an empty folder and writes into it.  The folder does
    not move after the build, so a file in it can name another by its path.
    The first process to ask for ``key`` builds it while the others wait; a
    build that raises leaves nothing, so the next process to ask builds again.
    The folder is shared, so a test must not write into it: :func:`copy_of`
    gives a copy.
    """
    root = _shared_root(tmp_path_factory)
    folder = root / key
    complete = root / f"{key}.complete"
    with _locked(root / f"{key}.lock"):
        if not complete.exists():
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir()
            try:
                build(folder)
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            complete.touch()
    return folder


def shared_object(tmp_path_factory, key: str, build: Callable[[], object]):
    """Return a new copy of the object that ``build`` returned once in this
    suite run.  The object must pickle."""
    def write(folder: Path) -> None:
        (folder / "object.pickle").write_bytes(
            pickle.dumps(build(), protocol=pickle.HIGHEST_PROTOCOL))
    folder = shared_folder(tmp_path_factory, key, write)
    return pickle.loads((folder / "object.pickle").read_bytes())


def copy_of(source: Path, destination: Path) -> Path:
    """Copy a shared file or folder to ``destination`` and return it."""
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        shutil.copy2(source, destination)
    return destination
