"""The limit on the CPU threads that one hifuku process uses.

Two libraries start CPU threads in a hifuku process.  The BLAS library of
NumPy and SciPy (usually OpenBLAS) and the Numba thread pool each start one
thread for each CPU.  This is correct for one process on a workstation.  It is
not correct when many processes share the CPUs, for example several jobs on
one node of a cluster, or the workers of a parallel test run.  Then each
process starts one thread for each CPU, and the threads compete for the same
CPUs.

:func:`set_threads` sets one limit for the two libraries.  The environment
variable ``HIFUKU_THREADS`` sets the limit when hifuku is imported, and the
option ``--threads`` of each ``hifuku`` command sets it for that command.
Without a limit, hifuku does not change the thread counts of the libraries.
Both libraries then use each CPU that the process can run on.

The NumPy and SciPy wheels for Apple silicon use Apple Accelerate as BLAS.
threadpoolctl cannot change the thread count of Accelerate, which reads it
from ``VECLIB_MAXIMUM_THREADS`` when it loads.  The import of hifuku gives
the count of ``HIFUKU_THREADS`` to that variable before NumPy loads.  On
such a system, :func:`set_threads` and ``--threads`` limit Numba only.
"""
from __future__ import annotations

import os
import sys
import warnings

from hifuku.constants import ACCELERATE_THREADS_VARIABLE, THREADS_VARIABLE

__all__ = ["available_cpus", "get_threads", "set_threads"]


def available_cpus() -> int:
    """Return the number of CPUs that this process can run on.

    On Linux, the count is the CPU affinity of the process.  A scheduler such
    as Slurm, or the ``taskset`` command, sets the affinity.  On a system
    without an affinity call, the count is ``os.cpu_count()``.

    Returns
    -------
    int
        The number of CPUs, at least 1.
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def set_threads(n: int | None) -> int:
    """Set the limit on the CPU threads of BLAS and of Numba.

    The function sets the BLAS thread count with threadpoolctl, and keeps it
    for the life of the process.  It loads the BLAS libraries of NumPy and of
    SciPy before it sets the count.  The function sets the Numba thread count
    with ``numba.set_num_threads``.

    The BLAS count applies to the whole process.  The Numba count applies
    only to the thread that calls this function.  A thread that starts
    later, also from the calling thread, starts with the full Numba thread
    pool.  hifuku runs its Numba work on the main thread, and calls this
    function from the main thread.  A caller that runs hifuku work on another
    thread must call this function in that thread.

    Parameters
    ----------
    n : int or None
        The number of threads.  None sets the number of CPUs that the
        process can run on (:func:`available_cpus`).  The Numba thread pool
        has a fixed size, ``numba.config.NUMBA_NUM_THREADS``.  A larger value
        is reduced to that size.

    Returns
    -------
    int
        The thread count now in force.

    Raises
    ------
    ValueError
        If ``n`` is less than 1.

    Warns
    -----
    UserWarning
        If ``n`` is larger than the Numba thread pool.
    """
    import numba
    import numpy  # noqa: F401  (loads the BLAS of NumPy)
    import scipy.linalg  # noqa: F401  (loads the BLAS of SciPy)
    from threadpoolctl import threadpool_limits

    most = numba.config.NUMBA_NUM_THREADS
    if n is None:
        n = min(available_cpus(), most)
    elif n < 1:
        raise ValueError(f"the thread count must be at least 1, not {n}")
    elif n > most:
        warnings.warn(
            f"{n} threads asked for, but the Numba thread pool has {most}; "
            f"hifuku uses {most}", stacklevel=2)
        n = most
    threadpool_limits(limits=n, user_api="blas")
    numba.set_num_threads(n)
    return n


def get_threads() -> int:
    """Return the CPU thread count in force for the calling thread.

    Returns
    -------
    int
        The Numba thread count of the calling thread.  In the thread that
        called :func:`set_threads`, it is also the BLAS thread count.
    """
    import numba
    return numba.get_num_threads()


def _environment_threads() -> int | None:
    """Return the thread count of ``HIFUKU_THREADS``, or None if it is not set.

    An empty value is the same as no value.

    Raises
    ------
    ValueError
        If the value is not a whole number, or is less than 1.
    """
    value = os.environ.get(THREADS_VARIABLE, "").strip()
    if not value:
        return None
    try:
        n = int(value)
    except ValueError:
        raise ValueError(f"{THREADS_VARIABLE} must be a whole number of "
                         f"threads, not {value!r}") from None
    if n < 1:
        raise ValueError(f"{THREADS_VARIABLE} must be at least 1, not {n}")
    return n


def limit_accelerate_from_environment() -> None:
    """Give the count of ``HIFUKU_THREADS`` to Apple Accelerate.

    Accelerate is the BLAS of the NumPy and SciPy wheels for Apple silicon.
    It reads ``VECLIB_MAXIMUM_THREADS`` once, when NumPy loads it, and
    threadpoolctl cannot change its count.  The function sets that variable
    to the count of ``HIFUKU_THREADS``, so call it before NumPy loads.

    The function does nothing when ``HIFUKU_THREADS`` is not set or is not
    a valid count (:func:`apply_environment` refuses such a value), when
    ``VECLIB_MAXIMUM_THREADS`` is already set, or when NumPy is already
    loaded.  Other BLAS libraries do not read the variable.
    """
    try:
        n = _environment_threads()
    except ValueError:
        return
    if n is None or ACCELERATE_THREADS_VARIABLE in os.environ or "numpy" in sys.modules:
        return
    os.environ[ACCELERATE_THREADS_VARIABLE] = str(n)


def apply_environment() -> None:
    """Set the thread limit from ``HIFUKU_THREADS``, if it is set.

    An empty value is the same as no value.

    Raises
    ------
    ValueError
        If the value is not a whole number, or is less than 1.
    """
    n = _environment_threads()
    if n is not None:
        set_threads(n)
