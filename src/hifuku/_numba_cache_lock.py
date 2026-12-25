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

A CPU dispatcher loads a function from the cache, compiles it, and saves it in
its ``compile`` method.  :func:`install` wraps that method.  For a dispatcher
that has a disk cache, the wrapper holds an advisory file lock for the full
method.  Processes on one machine that share a cache then take turns, and a
process that finds the cache filled loads it and writes nothing.  The compile
of a cached function also compiles the cached functions that it calls, so the
lock is nestable in a process.  The wrapper takes Numba's compiler lock first
and the file lock second.  A thread thus gets to the file lock only while it
holds the compiler lock, so the threads of one process take the file lock in
turn, and the two locks cannot deadlock.

A function without a disk cache does not take the file lock.  A cached
function that this process has compiled already does not take it either.
Numba asks such a function to compile each time it types a new caller, and
the wrapper returns before the lock when the overload is in memory.  A CUDA
kernel, a ufunc made with ``vectorize`` or ``guvectorize``, and a ``cfunc``
compile through other dispatchers, so they never take the lock.  The package
uses none of them with a disk cache, and a test fails if one gets it.  Thus
processes compile code without a disk cache at the same time and do not wait
for each other.

The lock uses ``fcntl.flock``, so it applies on Linux and macOS.  On a system
without ``fcntl``, the wrapper is not installed.  The lock does not reach
across machines that share a cache over a network file system.
"""
from __future__ import annotations

import functools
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

#: The attribute that marks the compile method as wrapped by :func:`install`.
_MARK = "_hifuku_cache_lock"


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
    """Wrap the compile method once per process.  Does nothing without ``fcntl``.

    A second import of this module, after a caller removed the ``hifuku``
    modules from ``sys.modules``, finds the compile method that an earlier
    import wrapped, and does not wrap it again.  Two wrappers would each take
    the file lock, and the second ``flock`` of one process, on a new open
    file, would wait for ever.
    """
    if fcntl is None or _STATE["installed"]:
        return
    from numba.core import sigutils
    from numba.core.caching import NullCache
    from numba.core.compiler_lock import global_compiler_lock
    from numba.core.dispatcher import Dispatcher

    if getattr(Dispatcher.compile, _MARK, False):
        _STATE["installed"] = True
        return
    unguarded = Dispatcher.compile

    @functools.wraps(unguarded)
    def compile(self, sig):
        if isinstance(self._cache, NullCache):
            return unguarded(self, sig)
        # Numba asks a cached callee to compile each time it types a caller.
        # An overload in memory needs no cache, so it does not take the lock.
        # This is the lookup of Dispatcher.compile, which Numba repeats under
        # its compiler lock.
        args, _ = sigutils.normalize_signature(sig)
        if self.overloads.get(tuple(args)) is not None:
            return unguarded(self, sig)
        # The compiler lock is reentrant, so Numba takes it again inside.
        with global_compiler_lock:
            _acquire()
            try:
                return unguarded(self, sig)
            finally:
                _release()

    setattr(compile, _MARK, True)
    Dispatcher.compile = compile
    _STATE["installed"] = True


def installed() -> bool:
    """Return True when the wrapper is installed in this process."""
    return _STATE["installed"]
