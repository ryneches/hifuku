"""Run WGSL kernels through wgpu.

The process holds one wgpu device, created on first use with a preference for
a high-performance adapter.  ``run_kernel`` runs one compute kernel with a fixed
binding convention, which the tests and the likelihood kernels share.

This module needs the extra ``hifuku[wgsl]``.  It imports wgpu only inside its
functions, so that ``import hifuku.wgsl.device`` works without it.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from hifuku.constants import WGSL_RUNTIME_GROUP
from hifuku.wgsl.arithmetic import Arithmetic, wgsl_source

_DEVICE = None


def _wgpu():
    try:
        import wgpu
    except ImportError as exc:
        raise ImportError("The WGSL engine needs wgpu-py.  Install the extra "
                          "hifuku[wgsl].") from exc
    return wgpu


# Adapter types in order of preference.  A software adapter runs the kernels on
# the CPU and serves for tests only.
_ADAPTER_ORDER = ("DiscreteGPU", "IntegratedGPU", "VirtualGPU", "CPU")


def choose_adapter(adapters):
    """Return the adapter to run the kernels on.

    An OpenGL adapter is never chosen: wgpu's OpenGL backend may lack compute
    shaders, and a request for a high-performance adapter can return one in
    place of a Vulkan adapter on the same machine.  Of the others, a discrete
    GPU comes first, then an integrated GPU, a virtual GPU and a CPU adapter.

    Raises
    ------
    RuntimeError
        If no adapter other than an OpenGL one is present.
    """
    usable = [a for a in adapters if a.info["backend_type"] != "OpenGL"]
    if not usable:
        raise RuntimeError("wgpu found no adapter other than OpenGL, which may lack "
                           "compute shaders.")

    def rank(adapter):
        kind = adapter.info["adapter_type"]
        return _ADAPTER_ORDER.index(kind) if kind in _ADAPTER_ORDER else len(_ADAPTER_ORDER)
    return min(usable, key=rank)


def default_device():
    """Return the process's wgpu device, and create it on first use.

    The adapter is the one :func:`choose_adapter` picks from all that wgpu
    finds.

    Raises
    ------
    ImportError
        If wgpu-py is not installed.  The message names the extra.
    RuntimeError
        If wgpu finds no adapter that :func:`choose_adapter` accepts.
    """
    global _DEVICE
    if _DEVICE is None:
        wgpu = _wgpu()
        adapter = choose_adapter(wgpu.gpu.enumerate_adapters_sync())
        _DEVICE = adapter.request_device_sync()
    return _DEVICE


def adapter_summary() -> str:
    """Return the adapter's device name, backend and type, for a log or a test."""
    info = default_device().adapter.info
    return f"{info['device']} ({info['backend_type']}, {info['adapter_type']})"


def storage_limit() -> int:
    """Return the largest storage buffer, in bytes, that one binding can hold."""
    return int(default_device().limits["max-storage-buffer-binding-size"])


def workgroup_limit() -> int:
    """Return the largest workgroup count that one dispatch dimension can hold."""
    return int(default_device().limits["max-compute-workgroups-per-dimension"])


def run_kernel(code: str, inputs: Sequence[np.ndarray], out_nbytes: int,
               workgroups: int, arithmetic: Arithmetic | None = None,
               scratch: Sequence[int] = ()) -> bytes:
    """Run the entry point ``main`` of ``code`` once, and return its output.

    Group 0 holds the inputs at bindings 0 to ``len(inputs) - 1``, as read-only
    storage, and the output at binding ``len(inputs)``, as read-write storage of
    ``out_nbytes`` bytes.  Each entry of ``scratch`` adds a read-write buffer of
    that many bytes, filled with zeros, at the bindings after the output.  The
    host does not read the scratch buffers.

    Group :data:`~hifuku.constants.WGSL_RUNTIME_GROUP`, binding 0, holds the
    runtime zero when ``arithmetic.needs_runtime``.  When ``arithmetic`` is
    None, the code holds no float-float library and no runtime group is bound.
    """
    wgpu = _wgpu()
    device = default_device()
    storage = wgpu.BufferUsage.STORAGE
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": device.create_shader_module(code=code), "entry_point": "main"})
    buffers = [device.create_buffer_with_data(data=np.ascontiguousarray(a), usage=storage)
               for a in inputs]
    output = device.create_buffer(size=out_nbytes, usage=storage | wgpu.BufferUsage.COPY_SRC)
    buffers.append(output)
    buffers.extend(device.create_buffer(size=nbytes, usage=storage) for nbytes in scratch)

    def bind(group, members):
        return device.create_bind_group(
            layout=pipeline.get_bind_group_layout(group),
            entries=[{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                     for i, b in enumerate(members)])

    groups = [(0, bind(0, buffers))]
    if arithmetic is not None and arithmetic.needs_runtime:
        zero = device.create_buffer_with_data(data=np.zeros(1, np.uint32), usage=storage)
        groups.append((WGSL_RUNTIME_GROUP, bind(WGSL_RUNTIME_GROUP, [zero])))
    encoder = device.create_command_encoder()
    compute_pass = encoder.begin_compute_pass()
    compute_pass.set_pipeline(pipeline)
    for index, group in groups:
        compute_pass.set_bind_group(index, group)
    compute_pass.dispatch_workgroups(workgroups)
    compute_pass.end()
    device.queue.submit([encoder.finish()])
    return bytes(device.queue.read_buffer(output))


_ROUNDING_PROBE = """
@group(0) @binding(0) var<storage, read> addends: array<f32>;
@group(0) @binding(1) var<storage, read_write> sums: array<f32>;
@compute @workgroup_size(1)
fn main() {
    ff_prelude();
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        sums[i] = addends[2u * i] + addends[2u * i + 1u];
    }
}
"""


def rounds_to_nearest() -> bool:
    """Return True when the device rounds float32 addition to nearest.

    WGSL does not specify a rounding mode.  The library's error-free
    transformations, and the error bounds it uses, assume rounding to nearest.
    The probe adds 0.75 and 0.25 units in the last place of 1 to 1 and to -1.
    Rounding to nearest gives 1 + ulp, 1, -(1 + ulp) and -1; rounding toward
    zero, upward or downward gives at least one other result.
    """
    arithmetic = Arithmetic("int", "split")
    ulp = 2.0 ** -23
    addends = np.array([1.0, 0.75 * ulp, 1.0, 0.25 * ulp,
                        -1.0, -0.75 * ulp, -1.0, -0.25 * ulp], dtype=np.float32)
    raw = run_kernel(wgsl_source(arithmetic) + _ROUNDING_PROBE, [addends], 16, 1, arithmetic)
    expected = np.array([1.0 + ulp, 1.0, -(1.0 + ulp), -1.0], dtype=np.float32)
    return bool(np.array_equal(np.frombuffer(raw, dtype=np.float32), expected))


_FMA_PROBE = """
@group(0) @binding(0) var<storage, read> factors: array<f32>;
@group(0) @binding(1) var<storage, read_write> residual: array<f32>;
@compute @workgroup_size(1)
fn main() {
    ff_prelude();
    let p = factors[0] * factors[1];
    residual[0] = fma(factors[0], factors[1], -p);
}
"""


def fused_fma() -> bool:
    """Return True when the device fuses ``fma``.

    The probe multiplies 1 + 2^-12 by itself.  The exact product is
    1 + 2^-11 + 2^-24, and rounding to float32 drops the 2^-24.  A fused fma
    returns that 2^-24 as the residual; an unfused one returns zero.
    """
    arithmetic = Arithmetic("int", "split")
    factor = np.float32(1.0 + 2.0 ** -12)
    raw = run_kernel(wgsl_source(arithmetic) + _FMA_PROBE,
                     [np.array([factor, factor], dtype=np.float32)], 4, 1, arithmetic)
    return float(np.frombuffer(raw, dtype=np.float32)[0]) != 0.0
