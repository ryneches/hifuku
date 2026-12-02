"""Shared skip mark for the tests that run WGSL on a device."""
import pytest


def _device_reason():
    try:
        from hifuku.wgsl.device import default_device
        default_device()
    except ImportError:
        return "wgpu is not installed (the extra hifuku[wgsl])"
    except RuntimeError as exc:
        return f"no WebGPU adapter: {exc}"
    return None


_REASON = _device_reason()
needs_device = pytest.mark.skipif(_REASON is not None, reason=_REASON or "")
