"""Tests of hifuku.wgsl.device on whatever adapter the machine has."""
import builtins

import numpy as np
import pytest

from hifuku.wgsl.arithmetic import ARITHMETICS, wgsl_source
from tests.wgsl_support import needs_device

COPY = """
@group(0) @binding(0) var<storage, read> source_values: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    let i = gid.x;
    if (i < arrayLength(&source_values)) { result[i] = source_values[i] * 2.0; }
}
"""


def test_default_device_names_the_extra(monkeypatch):
    import hifuku.wgsl.device as device_module
    real_import = builtins.__import__

    def refuse_wgpu(name, *args, **kwargs):
        if name == "wgpu" or name.startswith("wgpu."):
            raise ImportError("No module named 'wgpu'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(device_module, "_DEVICE", None)
    monkeypatch.setattr(builtins, "__import__", refuse_wgpu)
    with pytest.raises(ImportError, match=r"hifuku\[wgsl\]"):
        device_module.default_device()


def test_device_probe_turns_any_error_into_a_skip_reason():
    from tests.wgsl_support import device_reason

    class DriverError(Exception):
        """An error of the kind wgpu raises, which is not a RuntimeError."""

    def failing_probe():
        raise DriverError("the device was lost")

    reason = device_reason(failing_probe)
    assert "DriverError" in reason and "the device was lost" in reason


class _FakeAdapter:
    def __init__(self, backend, kind):
        self.info = {"device": f"{backend} {kind}", "backend_type": backend, "adapter_type": kind}


def test_choose_adapter_skips_opengl_and_prefers_hardware():
    from hifuku.wgsl.device import choose_adapter
    opengl = _FakeAdapter("OpenGL", "DiscreteGPU")
    software = _FakeAdapter("Vulkan", "CPU")
    integrated = _FakeAdapter("Metal", "IntegratedGPU")
    discrete = _FakeAdapter("Vulkan", "DiscreteGPU")
    assert choose_adapter([opengl, software, integrated, discrete]) is discrete
    assert choose_adapter([opengl, software, integrated]) is integrated
    assert choose_adapter([opengl, software]) is software
    with pytest.raises(RuntimeError, match="no adapter"):
        choose_adapter([opengl])


@needs_device
@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_runtime_binding_follows_the_variant(arithmetic):
    from hifuku.wgsl.device import run_kernel
    values = np.arange(256, dtype=np.float32)
    raw = run_kernel(wgsl_source(arithmetic) + COPY, [values], values.nbytes, 4, arithmetic)
    assert np.array_equal(np.frombuffer(raw, dtype=np.float32), 2 * values)


@needs_device
def test_rounds_to_nearest_on_this_device():
    from hifuku.wgsl.device import rounds_to_nearest
    # Every device the library was tested on rounds to nearest; the library's
    # exactness and its error bounds assume it.
    assert rounds_to_nearest() is True


@needs_device
def test_fused_fma_reports_this_device():
    from hifuku.wgsl.device import fused_fma
    assert fused_fma() in (True, False)


@needs_device
def test_adapter_summary_names_a_backend():
    from hifuku.wgsl.device import adapter_summary
    assert any(name in adapter_summary() for name in ("Vulkan", "Metal", "D3D12", "GL"))
