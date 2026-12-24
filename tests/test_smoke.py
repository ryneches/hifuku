"""Smoke tests: package version and day-zero GPU kernel."""

import numpy as np
import pytest
from numba import cuda

# The day-zero GPU-proof tests require a CUDA device.  They skip where none is
# present (for example a CPU-only CI runner), matching the rest of the suite.
# They are in the milestone group: every CUDA kernel test now fails first, and
# more precisely, when the toolchain is broken, and the compute capability
# check holds only on a Blackwell GPU.
requires_cuda = pytest.mark.skipif(
    not cuda.is_available(), reason="CUDA GPU not available"
)


def test_version_importable():
    import hifuku
    assert isinstance(hifuku.__version__, str)
    assert len(hifuku.__version__) > 0


def test_version_pep440():
    """Version must be PEP 440 compatible (not a dirty/untagged dev string)."""
    import hifuku
    from packaging.version import Version, InvalidVersion
    try:
        v = Version(hifuku.__version__)
    except InvalidVersion:
        pytest.fail(f"__version__ {hifuku.__version__!r} is not PEP 440 compliant")
    assert v >= Version("0.0.1"), f"Version {v} is below expected minimum"


@pytest.mark.milestone
@requires_cuda
def test_gpu_available():
    from numba import cuda
    assert cuda.is_available(), "CUDA must be available on this machine"


@pytest.mark.milestone
@requires_cuda
def test_gpu_compute_capability():
    """GB10 must be sm_12x (Blackwell)."""
    from numba import cuda
    dev = cuda.get_current_device()
    major, minor = dev.compute_capability
    assert major == 12, f"Expected sm_12x, got sm_{major}{minor}"


@pytest.mark.milestone
@requires_cuda
def test_vec_add_kernel():
    """Vector-add kernel must produce correct float32 results on the GPU."""
    from hifuku._cuda_probe import vec_add
    rng = np.random.default_rng(0)
    a = rng.random(4096).astype(np.float32)
    b = rng.random(4096).astype(np.float32)
    result = vec_add(a, b)
    expected = a + b
    max_err = float(np.max(np.abs(result - expected)))
    assert max_err < 1e-6, f"GPU vec_add max error {max_err:.2e} exceeds tolerance"


@pytest.mark.milestone
@requires_cuda
def test_probe_gpu_returns_info():
    from hifuku._cuda_probe import probe_gpu
    info = probe_gpu()
    assert info["cuda_available"] is True
    assert isinstance(info["name"], (str, bytes))
    assert len(info["compute_capability"]) == 2
