"""Phase 0 smoke tests: version-from-tag and day-zero GPU kernel."""

import numpy as np
import pytest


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
    # Phase 0 tag is v0.0.1
    assert v >= Version("0.0.1"), f"Version {v} is below expected phase-0 minimum"


def test_gpu_available():
    from numba import cuda
    assert cuda.is_available(), "CUDA must be available on this machine"


def test_gpu_compute_capability():
    """GB10 must be sm_12x (Blackwell)."""
    from numba import cuda
    dev = cuda.get_current_device()
    major, minor = dev.compute_capability
    assert major == 12, f"Expected sm_12x, got sm_{major}{minor}"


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


def test_probe_gpu_returns_info():
    from hifuku._cuda_probe import probe_gpu
    info = probe_gpu()
    assert info["cuda_available"] is True
    assert isinstance(info["name"], (str, bytes))
    assert len(info["compute_capability"]) == 2
