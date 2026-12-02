"""
Hifuku (被覆): phylogenetic tree-space survey by likelihood.

An elite-archive (MAP-Elites) survey over tree space, charted on a three-anchor
2D collective variable with a normalized branch-score metric.
"""

from hifuku._numba_cache_lock import install as _install_numba_cache_lock
from hifuku._version import __version__

# Before any cached function compiles, so that one process at a time fills
# Numba's on-disk cache.
_install_numba_cache_lock()

__all__ = ["__version__"]
