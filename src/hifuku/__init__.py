"""
Hifuku (被覆): phylogenetic tree-space survey by likelihood.

An elite-archive (MAP-Elites) survey over tree space, charted on a three-anchor
2D collective variable with a normalized branch-score metric.
"""

from hifuku._numba_cache_lock import install as _install_numba_cache_lock
from hifuku._version import __version__
from hifuku.threads import apply_environment as _apply_thread_environment
from hifuku.threads import get_threads, set_threads
from hifuku.threads import limit_accelerate_from_environment as _limit_accelerate

# Before NumPy loads: Apple Accelerate reads its thread count only then.
_limit_accelerate()

# Before any cached function compiles, so that one process at a time fills
# Numba's on-disk cache.
_install_numba_cache_lock()

# HIFUKU_THREADS, if it is set, limits the CPU threads of BLAS and Numba.
_apply_thread_environment()

__all__ = ["__version__", "get_threads", "set_threads"]
