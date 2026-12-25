"""Smoke tests: package version and the CUDA device."""

import pytest
from numba import cuda

# The CUDA device tests require a CUDA device.  They skip where none is
# present (for example a CPU-only CI runner), matching the rest of the suite.
# They are in the milestone group: every CUDA kernel test now fails first, and
# more precisely, when the toolchain is broken, and the compute capability
# check holds only on a Blackwell GPU.
requires_cuda = pytest.mark.skipif(
    not cuda.is_available(), reason="CUDA GPU not available"
)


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
