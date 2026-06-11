"""
Day-zero GPU proof: trivial vector-add kernel to confirm numba-cuda JITs
and runs on the GB10 (sm_12x / Blackwell).

This module is not part of the production API; it exists solely to verify
that the numba-cuda toolchain JITs and runs on this machine.
"""

import math

import numpy as np
from numba import cuda


@cuda.jit
def _vec_add_kernel(a, b, out):
    i = cuda.grid(1)
    if i < out.shape[0]:
        out[i] = a[i] + b[i]


def vec_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Add two float32 vectors on the GPU; return result as a host ndarray."""
    n = a.shape[0]
    threads = 256
    blocks = math.ceil(n / threads)

    d_a = cuda.to_device(a)
    d_b = cuda.to_device(b)
    d_out = cuda.device_array(n, dtype=np.float32)

    _vec_add_kernel[blocks, threads](d_a, d_b, d_out)
    cuda.synchronize()

    return d_out.copy_to_host()


def probe_gpu() -> dict:
    """Return basic GPU info dict; raises if CUDA is unavailable."""
    if not cuda.is_available():
        raise RuntimeError("CUDA is not available on this system")
    dev = cuda.get_current_device()
    return {
        "name": dev.name,
        "compute_capability": dev.compute_capability,
        "cuda_available": True,
    }
