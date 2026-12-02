"""Shared skips for the tests that run WGSL on a device."""
import pytest


def _default_probe():
    from hifuku.wgsl.device import default_device
    default_device()


def device_reason(probe=_default_probe):
    """Return why the WGSL device tests cannot run here, or None.

    Any error of the probe becomes a reason to skip: wgpu raises errors that
    are not RuntimeError, and an error at import would stop the collection of
    the whole test suite, not only of these tests.
    """
    try:
        probe()
    except ImportError:
        return "wgpu is not installed (the extra hifuku[wgsl])"
    except Exception as exc:
        return f"no usable WebGPU device: {type(exc).__name__}: {exc}"
    return None


_REASON = device_reason()
needs_device = pytest.mark.skipif(_REASON is not None, reason=_REASON or "")


def skip_unfused(arithmetic):
    """Skip the calling test when ``arithmetic`` needs an fma the device does not fuse."""
    from hifuku.wgsl.device import fused_fma
    if arithmetic.two_prod == "fma" and not fused_fma():
        pytest.skip("this device does not fuse fma")
