"""
Hifuku (被覆): phylogenetic likelihood field mapping over tree space.

GPU-accelerated multiple-walker well-tempered metadynamics in tree space,
biased along a restriction-invariant collective variable.
"""

from hifuku._version import __version__
from hifuku.gpu_metadynamics import feathered_warmup

__all__ = ["__version__", "feathered_warmup"]
