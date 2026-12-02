"""Let one process at a time load or fill Numba's on-disk cache.

Numba writes each cache file atomically, but the files of one function, and
those of a function and the cached functions it calls, are not written
atomically with respect to each other.  Two processes that compile the same
module at once can leave a cache in which one function's code refers to
another's under a name that the other process gave different code.  Every
process that loads that cache can then crash, until the cache is removed.
Numba's maintainers advise filling the cache from one process.  See
https://github.com/numba/numba/issues/10128 and
https://github.com/numba/numba/issues/11016.

Numba holds its process-wide compiler lock while it loads a function from the
cache, compiles it, and saves it, and it reports that lock through its event
API as ``numba:compiler_lock``.  :func:`install` registers a listener that holds
an advisory file lock for as long as the compiler lock is held in this process.
Processes on one machine that share a cache then take turns, and a process that
finds the cache filled loads it and writes nothing.

The lock uses ``fcntl.flock``, so it applies on Linux and macOS.  On a system
without ``fcntl`` the listener is not installed.  The lock does not reach
across machines that share a cache over a network file system.
"""
from __future__ import annotations

import hashlib
import tempfile
import threading
from pathlib import Path

try:
    import fcntl
except ImportError:          # Windows
    fcntl = None

_STATE_LOCK = threading.Lock()
_STATE = {"depth": 0, "file": None, "installed": False}


def lock_path() -> Path:
    """Return the lock file shared by the processes that share this cache.

    The name follows the cache directory: ``NUMBA_CACHE_DIR`` when it is set,
    and otherwise the package directory, next to which Numba writes the cache.
    """
    from numba.core import config
    where = config.CACHE_DIR or str(Path(__file__).resolve().parent)
    key = hashlib.sha256(where.encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"hifuku-numba-cache-{key}.lock"


def _acquire():
    with _STATE_LOCK:
        if _STATE["depth"] == 0:
            try:
                handle = open(lock_path(), "a")
                fcntl.flock(handle, fcntl.LOCK_EX)
            except OSError:
                # A lock that cannot be taken leaves Numba as it was.
                handle = None
            _STATE["file"] = handle
        _STATE["depth"] += 1


def _release():
    with _STATE_LOCK:
        _STATE["depth"] -= 1
        if _STATE["depth"] == 0 and _STATE["file"] is not None:
            fcntl.flock(_STATE["file"], fcntl.LOCK_UN)
            _STATE["file"].close()
            _STATE["file"] = None


def install() -> None:
    """Register the listener once per process.  Does nothing without ``fcntl``."""
    if fcntl is None or _STATE["installed"]:
        return
    from numba.core import event

    class _CacheLock(event.Listener):
        # Numba nests the compiler lock, and the threads of one process take
        # it in turn, so a count of open events tells when the last one ends.
        def on_start(self, ev):
            _acquire()

        def on_end(self, ev):
            _release()

    event.register("numba:compiler_lock", _CacheLock())
    _STATE["installed"] = True


def installed() -> bool:
    """Return True when the listener is registered in this process."""
    return _STATE["installed"]
