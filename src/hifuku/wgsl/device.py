"""Run WGSL kernels through wgpu.

The process holds one wgpu device, created on first use with a preference for
a high-performance adapter.  ``run_kernel`` runs one compute kernel with a fixed
binding convention, which the tests and the likelihood kernels share.  It
compiles a pipeline once for each source, and inside :func:`profiling` it
records the time of each call.

This module needs the extra ``hifuku[wgsl]``.  It imports wgpu only inside its
functions, so that ``import hifuku.wgsl.device`` works without it.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from hifuku.constants import WGSL_PIPELINE_CACHE_SIZE, WGSL_RUNTIME_GROUP
from hifuku.wgsl.arithmetic import Arithmetic, wgsl_source

_DEVICE = None
# The compiled pipeline of each (device, kernel source), least recently used
# first.  A pipeline belongs to the device that compiled it, so the device is
# part of the key.
_PIPELINES: OrderedDict = OrderedDict()
# The records that profiling() collects, or None outside it.
_RECORDS: list | None = None


@dataclass(frozen=True)
class KernelRecord:
    """The time one ``run_kernel`` call spent in each phase, in seconds.

    ``compiled`` is True when the call created the pipeline, and False when it
    reused one from the cache.  ``run_s`` runs from the submission of the
    dispatch to the end of the read of the output, so it holds the kernel and
    the copy back to the host.  The times are host wall time.
    """

    name: str
    compiled: bool
    compile_s: float
    upload_s: float
    run_s: float


@contextmanager
def profiling():
    """Collect one :class:`KernelRecord` for each ``run_kernel`` call inside.

    A ``profiling`` inside another one collects its own records, and passes
    them to the outer one when it ends.
    """
    global _RECORDS
    outer, _RECORDS = _RECORDS, []
    inner = _RECORDS
    try:
        yield inner
    finally:
        _RECORDS = outer
        if outer is not None:
            outer.extend(inner)


def clear_pipeline_cache() -> None:
    """Forget every compiled pipeline."""
    _PIPELINES.clear()


def cached_pipeline_count() -> int:
    """Return how many compiled pipelines the cache holds."""
    return len(_PIPELINES)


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
        clear_pipeline_cache()      # a pipeline belongs to one device
    return _DEVICE


def adapter_summary() -> str:
    """Return the adapter's device name, backend and type, for a log or a test."""
    info = default_device().adapter.info
    return f"{info['device']} ({info['backend_type']}, {info['adapter_type']})"


#: Caps that :func:`limited` sets on the device limits, by name.
_CAPS: dict = {}


@contextmanager
def limited(*, storage: int | None = None, buffer: int | None = None,
            workgroups: int | None = None, workgroup_storage: int | None = None):
    """Cap the limit functions of this module inside the ``with`` block.

    A survey that is prepared inside the block is sized as on a device with
    these limits, for example the WebGPU defaults that a browser grants.  A
    cap above the device's own limit has no effect.
    """
    saved = dict(_CAPS)
    for key, value in (("storage", storage), ("buffer", buffer),
                       ("workgroups", workgroups),
                       ("workgroup_storage", workgroup_storage)):
        if value is not None:
            _CAPS[key] = int(value)
    try:
        yield
    finally:
        _CAPS.clear()
        _CAPS.update(saved)


def _capped(key: str, own: int) -> int:
    return min(own, _CAPS[key]) if key in _CAPS else own


def _device_limit(device, name: str) -> int:
    """The limit ``name`` of ``device``, or of the default device for None."""
    return int((default_device() if device is None else device).limits[name])


def storage_limit(device=None) -> int:
    """Return the largest storage buffer, in bytes, that one binding can hold.

    The limit is that of ``device``, or of :func:`default_device` when
    ``device`` is None.
    """
    return _capped("storage", _device_limit(device, "max-storage-buffer-binding-size"))


def buffer_limit(device=None) -> int:
    """Return the largest buffer, in bytes, that the device creates.

    The limit is that of ``device``, or of :func:`default_device` when
    ``device`` is None.
    """
    return _capped("buffer", _device_limit(device, "max-buffer-size"))


def workgroup_limit(device=None) -> int:
    """Return the largest workgroup count that one dispatch dimension can hold.

    The limit is that of ``device``, or of :func:`default_device` when
    ``device`` is None.
    """
    return _capped("workgroups",
                   _device_limit(device, "max-compute-workgroups-per-dimension"))


def workgroup_storage_limit() -> int:
    """Return the largest workgroup memory, in bytes, that one kernel can declare."""
    return _capped("workgroup_storage",
                   int(default_device().limits["max-compute-workgroup-storage-size"]))


def run_kernel(code: str, inputs: Sequence[np.ndarray], out_nbytes: int,
               workgroups: int, arithmetic: Arithmetic | None = None,
               scratch: Sequence[int] = (), name: str | None = None) -> bytes:
    """Run the entry point ``main`` of ``code`` once, and return its output.

    Group 0 holds the inputs at bindings 0 to ``len(inputs) - 1``, as read-only
    storage, and the output at binding ``len(inputs)``, as read-write storage of
    ``out_nbytes`` bytes.  Each entry of ``scratch`` adds a read-write buffer of
    that many bytes, filled with zeros, at the bindings after the output.  The
    host does not read the scratch buffers.

    Group :data:`~hifuku.constants.WGSL_RUNTIME_GROUP`, binding 0, holds the
    runtime zero when ``arithmetic.needs_runtime``.  When ``arithmetic`` is
    None, the code holds no float-float library and no runtime group is bound.

    A pipeline is compiled once for each source and reused.  ``name`` labels
    the :class:`KernelRecord` that :func:`profiling` collects.
    """
    wgpu = _wgpu()
    device = default_device()
    storage = wgpu.BufferUsage.STORAGE
    start = time.perf_counter()
    pipeline, compiled = compute_pipeline(device, code)
    compiled_at = time.perf_counter()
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
        groups.append((WGSL_RUNTIME_GROUP, runtime_group(device, pipeline)))
    uploaded_at = time.perf_counter()
    encoder = device.create_command_encoder()
    compute_pass = encoder.begin_compute_pass()
    compute_pass.set_pipeline(pipeline)
    for index, group in groups:
        compute_pass.set_bind_group(index, group)
    compute_pass.dispatch_workgroups(workgroups)
    compute_pass.end()
    device.queue.submit([encoder.finish()])
    result = bytes(device.queue.read_buffer(output))
    record(KernelRecord(name or "kernel", compiled, compiled_at - start,
                        uploaded_at - compiled_at, time.perf_counter() - uploaded_at))
    return result


def compute_pipeline(device, code: str):
    """Return ``(pipeline, compiled)`` for the entry point ``main`` of ``code``.

    The pipeline comes from the cache when the device has compiled this source
    before, and ``compiled`` is then False.  The cache holds at most
    :data:`~hifuku.constants.WGSL_PIPELINE_CACHE_SIZE` pipelines and drops the
    least recently used one first.
    """
    key = (id(device), code)
    cached = _PIPELINES.get(key)
    if cached is not None:
        _PIPELINES.move_to_end(key)
        return cached[1], False
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": device.create_shader_module(code=code), "entry_point": "main"})
    _PIPELINES[key] = (device, pipeline)
    while len(_PIPELINES) > WGSL_PIPELINE_CACHE_SIZE:
        _PIPELINES.popitem(last=False)
    return pipeline, True


def runtime_group(device, pipeline):
    """The bind group that holds the runtime zero of the float-float library."""
    zero = device.create_buffer_with_data(data=np.zeros(1, np.uint32),
                                          usage=_wgpu().BufferUsage.STORAGE)
    return device.create_bind_group(
        layout=pipeline.get_bind_group_layout(WGSL_RUNTIME_GROUP),
        entries=[{"binding": 0, "resource": {"buffer": zero, "offset": 0,
                                             "size": zero.size}}])


def record(entry: KernelRecord) -> None:
    """Give ``entry`` to the innermost :func:`profiling`, if one is active."""
    if _RECORDS is not None:
        _RECORDS.append(entry)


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

    WGSL lets ``fma`` round twice (section 15.7.4.1), and a compiler may fuse
    it in one kernel and not in another: Mesa 26.0's Vulkan driver for Intel
    Xe fuses it in a kernel that only runs TwoProduct, and not in this probe
    or in the likelihood kernels.  A True result is therefore evidence, not
    proof, and a False result is enough to refuse the ``"fma"`` TwoProduct.
    """
    arithmetic = Arithmetic("int", "split")
    factor = np.float32(1.0 + 2.0 ** -12)
    raw = run_kernel(wgsl_source(arithmetic) + _FMA_PROBE,
                     [np.array([factor, factor], dtype=np.float32)], 4, 1, arithmetic)
    return float(np.frombuffer(raw, dtype=np.float32)[0]) != 0.0


_ERROR_FREE_PROBE = """
@group(0) @binding(0) var<storage, read> first: array<f32>;
@group(0) @binding(1) var<storage, read> second: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    let i = gid.x;
    if (i < arrayLength(&first)) {
        result[i] = vec4<f32>(ff_two_sum(first[i], second[i]),
                              ff_two_prod(first[i], second[i]));
    }
}
"""


def _error_free_pairs() -> tuple[np.ndarray, np.ndarray]:
    """Fixed operand pairs inside the domains of TwoSum and TwoProduct.

    The magnitudes span 2^-30 to 2^31, so every sum and every product lies
    in the domain (FF_TWO_SUM_MIN, FF_TWO_PROD_MIN).  A quarter of the pairs
    nearly cancel, where FastTwoSum loses its error term to a compiler that
    regroups it, and the first pair is the probe of :func:`fused_fma`, whose
    product has a nonzero error.
    """
    rng = np.random.default_rng(0)
    n = 4096
    a = ((rng.random(n) + 0.5) * np.exp2(rng.integers(-30, 31, n))).astype(np.float32)
    b = ((rng.random(n) + 0.5) * np.exp2(rng.integers(-30, 31, n))
         * rng.choice([-1.0, 1.0], n)).astype(np.float32)
    quarter = n // 4
    b[:quarter] = (-a[:quarter].astype(np.float64)
                   * (1 + rng.normal(0, 1e-6, quarter))).astype(np.float32)
    a[0] = b[0] = np.float32(1.0 + 2.0 ** -12)
    return a, b


def error_free_reason(arithmetic: Arithmetic, library: str | None = None) -> str | None:
    """Run TwoSum and TwoProduct of ``arithmetic`` on this device, and say if either is inexact.

    Each result must hold the exact sum or product: high + low equals it with
    no error, which ``math.fsum`` checks exactly.  ``library`` replaces the
    WGSL source of ``arithmetic``, so that a test can give a broken one.

    Returns None when both transformations are exact on every pair, and the
    reason when they are not.
    """
    a, b = _error_free_pairs()
    code = (library or wgsl_source(arithmetic)) + _ERROR_FREE_PROBE
    raw = run_kernel(code, [a, b], 16 * len(a), -(-len(a) // 64), arithmetic,
                     name="error-free probe")
    got = np.frombuffer(raw, dtype=np.float32).reshape(len(a), 4).astype(np.float64)
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    reasons = []
    for name, exact, high, low in (("TwoSum", None, got[:, 0], got[:, 1]),
                                   ("TwoProduct", a64 * b64, got[:, 2], got[:, 3])):
        terms = ((lambda i: [a64[i], b64[i]]) if exact is None
                 else (lambda i, exact=exact: [exact[i]]))
        inexact = sum(math.fsum([*terms(i), -high[i], -low[i]]) != 0.0
                      for i in range(len(a)))
        if inexact:
            reasons.append(f"{name} is inexact on {inexact} of {len(a)} pairs")
    return "; ".join(reasons) or None


def error_free_expected() -> dict:
    """The pairs of :func:`error_free_reason` with the exact result of each
    transformation, for a host that cannot check exactness itself (the
    browser compares the device's words with these).

    Each pair whose sum or product is a tie between two f32 values is left
    out, so that the rounded high part is the same under rounding to
    nearest with either tie rule.  The low parts are the exact errors, which
    f32 holds.  Returns float32 arrays ``a``, ``b``, ``sum_hi``, ``sum_lo``,
    ``product_hi`` and ``product_lo``.
    """
    a, b = _error_free_pairs()
    keep, out = [], {k: [] for k in ("sum_hi", "sum_lo", "product_hi", "product_lo")}
    for x, y in zip(a.astype(np.float64), b.astype(np.float64)):
        total = math.fsum([x, y])            # the exact sum, correctly rounded
        product = x * y                      # exact: two 24-bit significands
        parts = []
        for value, name in ((total, "sum"), (product, "product")):
            high = np.float32(value)
            if float(high) != value:
                other = np.nextafter(high, np.float32(np.inf if value > high else -np.inf))
                if abs(value - float(high)) == abs(value - float(other)):
                    break                    # a tie, or a double rounding near one
            parts.append((name, float(high)))
        else:
            keep.append(True)
            (_, s), (_, p) = parts
            out["sum_hi"].append(s)
            out["sum_lo"].append(math.fsum([x, y, -s]))
            out["product_hi"].append(p)
            out["product_lo"].append(product - p)
            continue
        keep.append(False)
    keep = np.array(keep)
    return {"a": a[keep], "b": b[keep],
            **{k: np.array(v, dtype=np.float32) for k, v in out.items()}}
