"""Benchmark the hifuku engines on this machine, in one record format.

Each run times the workloads of the CPU, CUDA and WGSL engines that are
present on the machine, and writes one JSON object per measurement.  Runs
from many machines concatenate into one table, with ``load``, for plotting
and analysis.

A plain ``run`` surveys the problem classes of the study benchmark-classes (the
``classes`` workload): for each class and engine, how long a survey takes to
make a given number of variations, up to a horizon or a time cap.  The other
workloads (calibration, kernels, engine calls and whole surveys) serve the
development of the engines, and run only when a level or a workload names
them.

CUDA and Metal rarely share a machine, so the engines are compared through
the WGSL engine, which runs on both.  On an NVIDIA machine, the WGSL engine
(through Vulkan) and the CUDA engine share the hardware, and their ratio is
the cost of the engine and its API.  Across machines, the WGSL engine runs the
same kernels, and the calibration workloads measure each device: its copy
bandwidth, its float32 fma throughput and the cost of one submission.  An
analysis can divide a time by these to compare devices, or read the raw times
as performance in practice.  The CPU engine is a reference on every machine.

Usage
-----
    python scripts/bench.py run                       # the problem classes
    python scripts/bench.py run --classes dna --engine wgsl
    python scripts/bench.py run --level calibration kernel --size medium
    python scripts/bench.py run --size medium --level kernel
    python scripts/bench.py run --workload walk_pass --engine wgsl cuda
    python scripts/bench.py load runs/*.jsonl --to table.parquet
    python scripts/bench.py profile                   # the WebGPU device's profile
    python scripts/bench.py pack run.jsonl            # one JSON document, to share
    python scripts/bench.py import 123                # the run in GitHub issue 123
    python studies/halting/build.py survey            # surveys to the halt, once

Files
-----
A run writes its records to a JSON Lines file as it goes, one record per
line, flushed as each is measured, so that a run that stops early keeps what
it measured.  When the run ends, ``run`` packs them into one JSON document
(:func:`pack`): the schema, the run and the machine once, then the
measurements.  That is the file to share and to record.  ``--out`` with a
``.jsonl`` name keeps the JSON Lines file instead.  ``load`` reads both.  The
browser benchmark writes the same JSON document.

The record
----------
Each line holds ``schema``, ``run`` (one id per invocation), ``time``,
``machine`` (host, OS, CPU, memory, versions, the WebGPU adapter and the CUDA
device), ``level`` (calibration, kernel, engine or survey), ``workload``,
``engine``, ``params``, ``metric``, ``unit``, ``values`` (every repeat after
the warm-up), ``warmup``, ``status`` (ok, skipped or error, with ``reason``)
and ``timing``.  ``timing`` says what a time holds: ``host`` runs from the
submission to the end of the device work, waited on the host, and holds the
cost of the submission; ``device`` runs from a CUDA launch to its
synchronize; ``events`` is GPU time between two CUDA events; ``wall`` is
elapsed host time of a whole call; it is null for a metric that is not a
time, such as the niches a survey filled.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import json
import os
import pathlib
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from collections.abc import Callable, Iterable

import numpy as np

#: The version of the record format.
SCHEMA = 1
LEVELS = ("calibration", "kernel", "engine", "survey")
ENGINES = ("cpu", "cuda", "wgsl")
SIZES = ("smoke", "small", "medium", "large")


# -- the machine --------------------------------------------------------------

# The checkout that holds this script.  Its commit goes into every record.
_CHECKOUT = pathlib.Path(__file__).resolve().parents[1]


def _package_outside_checkout() -> str | None:
    """A message when hifuku is not imported from the checkout, else None.

    A record names the commit of the checkout.  When Python imports hifuku from
    another place, for example a copy installed without ``-e``, the run times
    code that the commit does not hold.
    """
    import hifuku
    package = pathlib.Path(hifuku.__file__).resolve().parent
    source = _CHECKOUT / "src"
    if package.is_relative_to(source):
        return None
    return (f"hifuku is imported from {package}, not from {source}.  The records "
            f"would name the commit of the checkout, but the run would time other "
            f"code.  Install the checkout in this environment with\n"
            f"  python -m pip install --no-deps -e {_CHECKOUT}")

def _git(*args) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5,
                             cwd=pathlib.Path(__file__).parent)
        return out.stdout if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_commit() -> str | None:
    out = _git("rev-parse", "HEAD")
    return out.strip() or None if out is not None else None


def _git_dirty() -> bool | None:
    """True when the tree has changes that the commit does not hold."""
    out = _git("status", "--porcelain", "--untracked-files=no")
    return None if out is None else bool(out.strip())


def _wgpu_version() -> str | None:
    try:
        import wgpu
        return wgpu.__version__
    except Exception:  # noqa: BLE001 - not installed
        return None


def _adapter() -> dict | None:
    try:
        import wgpu
        from hifuku.wgsl.device import default_device
        device = default_device()
    except Exception:  # noqa: BLE001 - no WebGPU device of any kind
        return None
    info = device.adapter.info
    return {"device": info.get("device"), "vendor": info.get("vendor"),
            "architecture": info.get("architecture"),
            "backend": info.get("backend_type"), "type": info.get("adapter_type"),
            "description": info.get("description"), "wgpu": wgpu.__version__,
            "max_binding_bytes": int(device.limits["max-storage-buffer-binding-size"]),
            "max_buffer_bytes": int(device.limits["max-buffer-size"])}


def _profile() -> dict | None:
    """The WebGPU device's profile (:func:`hifuku.wgsl.profile.profile`):
    what WGSL leaves to it, how it meets the accuracy rules, and the
    float-float variants it supports.  None without a device."""
    if _adapter() is None:
        return None
    try:
        from hifuku.wgsl.profile import profile
        return profile()
    except Exception as exc:  # noqa: BLE001 - recorded in place of the profile
        return {"error": f"{type(exc).__name__}: {exc}"}


def _cuda_device() -> dict | None:
    try:
        from numba import cuda
        if not cuda.is_available():
            return None
        dev = cuda.get_current_device()
        name = dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name)
        return {"name": name, "compute_capability": "%d.%d" % dev.compute_capability,
                "multiprocessors": int(dev.MULTIPROCESSOR_COUNT),
                "driver": ".".join(map(str, cuda.cudadrv.driver.driver.get_version())),
                "runtime": ".".join(map(str, cuda.runtime.get_version()))}
    except Exception:  # noqa: BLE001 - no CUDA of any kind
        return None


def machine() -> dict:
    """What this machine is, for every record of the run.

    ``commit`` and ``dirty`` name the code that ran.  ``hifuku_installed`` is
    the version the package metadata holds, which an editable install sets
    when it is installed, so it can name an older commit.  ``runtime`` is
    ``python`` here and ``browser`` in a record of the browser benchmark.
    ``profile`` is the WebGPU device's profile, whose ``summary`` and
    ``behavior`` the platforms page shows.
    """
    import numba

    from hifuku.system import cpu_model, memory_bytes
    try:
        from hifuku._version import __version__ as hifuku_version
    except Exception:  # noqa: BLE001 - an uninstalled tree
        hifuku_version = None
    return {"host": socket.gethostname(), "os": platform.platform(),
            "cpu": cpu_model(), "cpus": os.cpu_count(), "memory_bytes": memory_bytes(),
            "python": platform.python_version(), "numpy": np.__version__,
            "numba": numba.__version__, "wgpu": _wgpu_version(),
            "hifuku_installed": hifuku_version, "commit": _git_commit(),
            "dirty": _git_dirty(), "adapter": _adapter(), "cuda": _cuda_device(),
            "runtime": "python", "profile": _profile()}


def engines_present() -> dict:
    """Each engine, mapped to True or to the reason it cannot run here."""
    present = {"cpu": True}
    present["cuda"] = True if _cuda_device() else "no CUDA device"
    if _adapter() is None:
        present["wgsl"] = "no WebGPU device, or wgpu is not installed"
    else:
        # The first WGSL call chooses the float-float arithmetic by running
        # probe kernels.  Choosing it here keeps them out of every timing.  An
        # adapter on which no variant passes cannot run the engine, and the
        # rest of the run goes on without it.
        import hifuku.wgsl.likelihood as likelihood
        try:
            likelihood.choose_arithmetic()
            present["wgsl"] = True
        except Exception as exc:  # noqa: BLE001 - recorded as the skip reason
            present["wgsl"] = f"no float-float arithmetic: {type(exc).__name__}: {exc}"
    return present


# -- timing -------------------------------------------------------------------

def time_wgsl(call: Callable, repeats: int, names: Iterable[str] | None = None,
              warmup: int = 1) -> tuple[list, list]:
    """``(warmup, values)``: seconds of the WGSL work in each call.

    Each value sums the host-timed records of the kernels named ``names``
    (every kernel when None), from the submission to the end of the device
    work.  Compilation is not in a record's run time.
    """
    names = None if names is None else set(names)
    out = [sum(r.run_s for r in records if names is None or r.name in names)
           for records in wgsl_records(call, warmup + repeats)]
    return out[:warmup], out[warmup:]


def wgsl_records(call: Callable, calls: int) -> list:
    """The kernel records of each of ``calls`` calls, one list per call."""
    from hifuku.wgsl.device import profiling
    out = []
    for _ in range(calls):
        with profiling() as records:
            call()
        out.append(list(records))
    return out


def compile_record(params: dict, call: Callable, names: Iterable[str] | None = None) -> dict:
    """The time to compile the pipelines of ``call``'s kernels, from a first
    call with no pipeline in the cache.  The kernels are then cached, so a
    later timing holds none of this."""
    from hifuku.wgsl.device import clear_pipeline_cache
    names = None if names is None else set(names)
    clear_pipeline_cache()
    (records,) = wgsl_records(call, 1)
    seconds = sum(r.compile_s for r in records if names is None or r.name in names)
    return measured(params, [], [seconds], "wall", metric="compile_seconds")


def time_cuda(call: Callable, repeats: int, warmup: int = 1,
              before: Callable | None = None) -> tuple[list, list]:
    """``(warmup, values)``: seconds from a launch to its synchronize.

    ``before``, when given, runs before each call and outside its timing, for
    example to put a new input on the device.
    """
    from numba import cuda
    out = []
    for _ in range(warmup + repeats):
        if before is not None:
            before()
        cuda.synchronize()
        start = time.perf_counter()
        call()
        cuda.synchronize()
        out.append(time.perf_counter() - start)
    return out[:warmup], out[warmup:]


def time_host(call: Callable, repeats: int, warmup: int = 1) -> tuple[list, list]:
    """``(warmup, values)``: elapsed seconds of host work."""
    out = []
    for _ in range(warmup + repeats):
        start = time.perf_counter()
        call()
        out.append(time.perf_counter() - start)
    return out[:warmup], out[warmup:]


def measured(params: dict, warmup: list, values: list, timing: str,
             metric: str = "seconds", unit: str = "s") -> dict:
    return {"params": params, "metric": metric, "unit": unit, "values": list(values),
            "warmup": list(warmup), "timing": timing}


def rate(record: dict, metric: str, unit: str, amount: float) -> dict:
    """The same measurement as ``amount`` per second."""
    return {**record, "metric": metric, "unit": unit,
            "values": [amount / v for v in record["values"]],
            "warmup": [amount / v for v in record["warmup"]]}


# -- the registry -------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Workload:
    """One workload: ``run(engine, size, repeats)`` yields measured records.

    A workload with ``default`` runs when ``run`` names no level and no
    workload; the others run only when asked for, by level or by name.
    """

    level: str
    name: str
    engines: tuple
    run: Callable
    default: bool = False


WORKLOADS: dict = {}


def workload(level: str, name: str, engines: tuple, default: bool = False):
    def register(fn):
        WORKLOADS[(level, name)] = Workload(level, name, engines, fn, default)
        return fn
    return register


# -- calibration --------------------------------------------------------------

#: Words copied by the bandwidth workload, invocations of the fma workload.
_CALIBRATION = {"smoke": (1 << 18, 1 << 12), "small": (1 << 24, 1 << 16),
                "medium": (1 << 26, 1 << 18), "large": (1 << 28, 1 << 20)}
#: The least time one submission of a calibration takes.  A submission runs as
#: many dispatches as this needs, so that its own cost is a small part of it.
_CALIBRATION_SECONDS = {"smoke": 0.002, "small": 0.05, "medium": 0.1, "large": 0.2}
#: The most dispatches one calibration submission runs.
_CALIBRATION_DISPATCHES = 4096
#: Iterations of the fma loop; each does four independent fma chains.
_FMA_LOOP = 1024


def _amortized(run_n: Callable, timer: Callable, target: float, repeats: int):
    """``(dispatches, warmup, values)`` for a kernel run ``dispatches`` times
    in one submission, with each value the time of one dispatch.

    The count doubles from one until a submission takes ``target`` seconds,
    and the doubling runs are the warm-up.  A submission costs the same
    whatever it holds, so this divides that cost among many dispatches, where
    one dispatch of a small kernel would be mostly submission.  A first run,
    which compiles the kernel, is not part of the doubling.  Each count is
    judged by the faster of two runs, so that one run the host slowed, for
    example by preempting the process, cannot stop the doubling early.

    Another process on the same device can slow both runs of a count.  The
    timed repeats then show it: a submission much shorter than the target.
    The count then doubles again, the repeats it replaces join the warm-up,
    and the repeats are timed again.
    """
    _w, (first,) = timer(lambda: run_n(1), 1, warmup=0)
    n, warmup = 1, [first]
    while True:
        _w, pair = timer(lambda: run_n(n), 2, warmup=0)
        warmup.extend(s / n for s in pair)
        if min(pair) >= target or n >= _CALIBRATION_DISPATCHES:
            break
        n *= 2
    while True:
        _w, values = timer(lambda: run_n(n), repeats, warmup=0)
        if min(values) >= 0.5 * target or n >= _CALIBRATION_DISPATCHES:
            return n, warmup, [v / n for v in values]
        warmup.extend(v / n for v in values)
        n *= 2


def _binding_words(words: int) -> int:
    """``words`` within one storage binding of the WebGPU adapter, if any, so
    that both engines copy the same amount on one machine."""
    adapter = _adapter()
    if adapter is None:
        return words
    return min(words, adapter["max_binding_bytes"] // 4)


def _wgsl_kernels():
    from hifuku.constants import WGSL_WORKGROUP_SIZE as G
    index = f"let i = id.x + id.y * groups.x * {G}u;"
    head = (f"@compute @workgroup_size({G})\nfn main(@builtin(global_invocation_id) id: "
            f"vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {{\n    {index}\n")
    copy = ("@group(0) @binding(0) var<storage, read> source: array<u32>;\n"
            "@group(0) @binding(1) var<storage, read_write> sink: array<u32>;\n"
            + head + "    if (i < arrayLength(&sink)) { sink[i] = source[i]; }\n}\n")
    # One count per workgroup, so that the host can tell that every dispatch
    # ran: _fma_checked compares the count with the dispatches it submitted.
    fma_loop = ("@group(0) @binding(0) var<storage, read_write> sink: array<f32>;\n"
                "@group(0) @binding(1) var<storage, read_write> count: atomic<u32>;\n"
                + head.replace("vec3<u32>)", "vec3<u32>,\n        @builtin(local_invocation_index) "
                               "lid: u32)", 1)
                + "    if (lid == 0u) { atomicAdd(&count, 1u); }\n"
                "    if (i >= arrayLength(&sink)) { return; }\n"
                "    var a = f32(i) * 1e-9; var b = a + 1e-9; var c = b + 1e-9; "
                "var d = c + 1e-9;\n"
                f"    for (var k = 0u; k < {_FMA_LOOP}u; k = k + 1u) {{\n"
                "        a = fma(a, 0.999, 1e-7); b = fma(b, 0.999, 1e-7);\n"
                "        c = fma(c, 0.999, 1e-7); d = fma(d, 0.999, 1e-7);\n"
                "    }\n    sink[i] = a + b + c + d;\n}\n")
    empty = ("@group(0) @binding(0) var<storage, read_write> sink: array<u32>;\n"
             + head + "    if (i == 0u) { sink[0] = sink[0] + 1u; }\n}\n")
    return copy, fma_loop, empty


@functools.cache
def _cuda_kernels():
    """The CUDA kernels of the workloads, by name.

    Each kernel is made once per process, so Numba compiles it once for each
    argument signature, however many cases launch it.
    """
    import numba
    from numba import cuda, float32
    from numba.cuda.random import xoroshiro128p_next

    from hifuku.chain_tree import combine_leaf_values_device, leaf_value_device
    from hifuku.gpu_walk import _recompute_p_mat_device
    from hifuku.metric.device import ref_index_device

    @cuda.jit
    def copy(source, sink):
        i = cuda.grid(1)
        if i < sink.size:
            sink[i] = source[i]

    @cuda.jit
    def fma_loop(sink):
        i = cuda.grid(1)
        if i >= sink.size:
            return
        a = float32(i) * float32(1e-9)
        b = a + float32(1e-9)
        c = b + float32(1e-9)
        d = c + float32(1e-9)
        for _ in range(_FMA_LOOP):
            a = cuda.fma(a, float32(0.999), float32(1e-7))
            b = cuda.fma(b, float32(0.999), float32(1e-7))
            c = cuda.fma(c, float32(0.999), float32(1e-7))
            d = cuda.fma(d, float32(0.999), float32(1e-7))
        sink[i] = a + b + c + d

    @cuda.jit
    def empty(sink):
        if cuda.grid(1) == 0:
            sink[0] += 1

    @cuda.jit
    def draws(states, out):
        m = cuda.grid(1)
        if m < out.size:
            acc = numba.uint64(0)
            for _ in range(1024):
                acc ^= xoroshiro128p_next(states, m)
            out[m] = acc

    @cuda.jit
    def keys(leaves, order, clade, out):
        m = cuda.grid(1)
        if m < out.size:
            acc = numba.uint64(0)
            for i in range(leaves.size):
                clade[m, i] = leaf_value_device(numba.int32(leaves[i]))
            for i in range(order.shape[0]):
                c = combine_leaf_values_device(clade[m, order[i, 1]],
                                               clade[m, order[i, 2]])
                clade[m, order[i, 0]] = c
                acc ^= c
            out[m] = acc

    @cuda.jit
    def search(table, queries, out):
        m = cuda.grid(1)
        if m < out.size:
            acc = numba.int32(0)
            n = queries.size
            for q in range(n):
                acc ^= ref_index_device(queries[(m * 7919 + q) % n], table,
                                        numba.int32(table.size))
            out[m] = acc

    @cuda.jit
    def rebuild(edge_len, P, U, eigvals, inv_sqrt_pi, sqrt_pi, n_states):
        k = cuda.grid(1)
        if k < edge_len.shape[1]:
            _recompute_p_mat_device(0, k, edge_len, P, U, eigvals,
                                    inv_sqrt_pi, sqrt_pi, n_states)

    return {"copy": copy, "fma_loop": fma_loop, "empty": empty, "draws": draws,
            "keys": keys, "search": search, "rebuild": rebuild}


@workload("calibration", "copy_bandwidth", ("wgsl", "cuda"))
def _copy_bandwidth(engine, size, repeats):
    """A copy by a compute kernel, one word per invocation, on both engines."""
    words = _binding_words(_CALIBRATION[size][0])
    target = _CALIBRATION_SECONDS[size]
    params = {"bytes_moved": 8 * words, "method": "kernel", "target_seconds": target}
    if engine == "wgsl":
        from hifuku.wgsl.resident import Resident, Step
        from hifuku.constants import WGSL_WORKGROUP_SIZE as G
        r = Resident()
        r.alloc("source", np.uint32, (words,), fill=1)
        r.alloc("sink", np.uint32, (words,))
        step = Step(_wgsl_kernels()[0], r.grid(-(-words // G)), ("source", "sink"),
                    name="copy")
        n, warm, values = _amortized(lambda k: r.run([step] * k), time_wgsl, target,
                                     repeats)
        record = measured({**params, "dispatches": n}, warm, values, "host")
        r.release()
    else:
        from numba import cuda

        copy = _cuda_kernels()["copy"]
        source = cuda.device_array(words, np.uint32)
        sink = cuda.device_array(words, np.uint32)

        def run_n(k):
            for _ in range(k):
                copy[-(-words // 256), 256](source, sink)
        n, warm, values = _amortized(run_n, time_cuda, target, repeats)
        record = measured({**params, "dispatches": n}, warm, values, "device")
    yield record
    yield rate(record, "bandwidth", "GB/s", 8 * words / 1e9)


#: The largest relative difference between an fma loop's result on the
#: device and on the host.  The host rounds the multiply and the add apart;
#: a device may fuse them, which moves a step by at most half a unit in the
#: last place, 6e-8 relative, and the loop's contraction (0.999 per step)
#: keeps the sum of those moves over 1024 steps below 641 of them, 3.8e-5
#: relative.  A loop one iteration short misses by 5.6e-4.
FMA_TOLERANCE = 2e-4


def fma_expected(indices) -> np.ndarray:
    """The fma kernel's result at each invocation index, on the host.

    The kernel's float32 recurrence, with the multiply and the add rounded
    apart: ``x = fma(x, 0.999, 1e-7)``, 1024 times, from four starts.
    """
    f = np.float32
    i = np.asarray(indices, dtype=np.float32)
    a = i * f(1e-9)
    b = a + f(1e-9)
    c = b + f(1e-9)
    d = c + f(1e-9)
    chains = [a, b, c, d]
    for _ in range(_FMA_LOOP):
        chains = [x * f(0.999) + f(1e-7) for x in chains]
    a, b, c, d = chains
    return (a + b + c + d).astype(np.float64)


def fma_check_reason(sink, launched: int | None = None, counted: int | None = None):
    """Why the fma loop's results do not show its work, or None.

    ``sink`` must match :func:`fma_expected` within :data:`FMA_TOLERANCE`,
    and ``counted``, the workgroups the kernel counted, must be ``launched``.
    """
    sink = np.asarray(sink, dtype=np.float64)
    expected = fma_expected(np.arange(len(sink)))
    off = np.abs(sink - expected) / expected
    if not np.all(off <= FMA_TOLERANCE):
        k = int(np.argmax(np.where(np.isfinite(off), off, np.inf)))
        return (f"the fma loop's result at invocation {k} is {sink[k]:.6g}, not "
                f"{expected[k]:.6g}: the device did not run the loop as written")
    if launched is not None and counted != launched % 2**32:
        return (f"the kernel counted {counted} workgroups of the {launched} submitted: "
                f"some dispatches did not run")
    return None


@workload("calibration", "fma_throughput", ("wgsl", "cuda"))
def _fma_throughput(engine, size, repeats):
    n_inv = _CALIBRATION[size][1]
    target = _CALIBRATION_SECONDS[size]
    flops = 2 * 4 * _FMA_LOOP * n_inv
    params = {"invocations": n_inv, "loop": _FMA_LOOP, "flops": flops,
              "target_seconds": target}
    if engine == "wgsl":
        from hifuku.wgsl.resident import Resident, Step
        from hifuku.constants import WGSL_WORKGROUP_SIZE as G
        r = Resident()
        r.alloc("sink", np.float32, (n_inv,))
        r.alloc("count", np.uint32, (1,))
        grid = r.grid(-(-n_inv // G))
        step = Step(_wgsl_kernels()[1], grid, ("sink", "count"), name="fma")
        per_dispatch = int(np.prod(grid))
        submitted = 0

        def run_n(k):
            nonlocal submitted
            submitted += k
            r.run([step] * k)
        n, warm, values = _amortized(run_n, time_wgsl, target, repeats)
        reason = fma_check_reason(r.read("sink", 0, n_inv), submitted * per_dispatch,
                                  int(r.read("count", 0, 1)[0]))
        r.release()
        if reason is not None:
            raise RuntimeError(reason)
        record = measured({**params, "dispatches": n, "checked": True}, warm, values, "host")
    else:
        from numba import cuda

        fma_loop = _cuda_kernels()["fma_loop"]
        sink = cuda.device_array(n_inv, np.float32)

        def run_n(k):
            for _ in range(k):
                fma_loop[-(-n_inv // 128), 128](sink)
        n, warm, values = _amortized(run_n, time_cuda, target, repeats)
        reason = fma_check_reason(sink.copy_to_host())
        if reason is not None:
            raise RuntimeError(reason)
        record = measured({**params, "dispatches": n, "checked": True}, warm, values, "device")
    yield record
    yield rate(record, "fma_throughput", "GFLOP/s", flops / 1e9)


@workload("calibration", "submission", ("wgsl", "cuda"))
def _submission(engine, size, repeats):
    """The cost of one submission, or launch, of a kernel that does nothing."""
    if engine == "wgsl":
        from hifuku.wgsl.resident import Resident, Step
        r = Resident()
        r.alloc("sink", np.uint32, (1,))
        step = Step(_wgsl_kernels()[2], 1, ("sink",), name="empty")
        record = measured({}, *time_wgsl(lambda: r.run([step]), repeats), "host")
        r.release()
    else:
        from numba import cuda

        empty = _cuda_kernels()["empty"]
        sink = cuda.device_array(1, np.uint32)
        record = measured({}, *time_cuda(lambda: empty[1, 32](sink), repeats), "device")
    yield record


# -- shared cases -------------------------------------------------------------

#: Walkers, taxa and alignment patterns of the walker workloads.
_WALKERS = {"smoke": (8, 16, 50), "small": (64, 64, 200), "medium": (256, 512, 500),
            "large": (1024, 1024, 1000)}
_SYMBOLS = {4: "ACGT", 20: "ACDEFGHIKLMNPQRSTVWY"}


@dataclasses.dataclass
class Case:
    """Walkers in one leaf order, their alignment and model, and a chart."""

    states: np.ndarray          # float32 (M, 4 n_nodes), canonical
    trees: list                 # the walkers, in the shared leaf order
    anchors: tuple
    triangle: object
    alignment: object
    model: object
    table: object
    leaf_rows: np.ndarray


def _case(walkers: int, taxa: int, patterns: int, n_states: int = 4, seed: int = 0) -> Case:
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.pruning import _leaf_rows
    from hifuku.substitution import jc69, lg
    from hifuku.synthetic_trees import ordered_random_newick
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    from hifuku.walk_state import canon_leaf_names, canonical_flat, flatten_host, relabel_to

    rng = np.random.default_rng(seed)
    table = TaxonTable()
    labels = [f"t{i}" for i in range(taxa)]
    trees = [read_tree(ordered_random_newick(labels, rng), table, from_string=True)
             for _ in range(walkers + 3)]
    for t in trees:
        _set_global_leaf_indices(t, table)
    canon = canon_leaf_names(trees[0], table)
    walking = [relabel_to(t, canon, table) for t in trees[:walkers]]
    for t in walking:
        _set_global_leaf_indices(t, table)
    states = np.stack([canonical_flat(flatten_host(
        t.parent, t.left_child, t.right_child, np.nan_to_num(t.edge_len), t.n_nodes),
        t.n_nodes, t.n_leaves) for t in walking])
    symbols = list(_SYMBOLS[n_states])
    with tempfile.TemporaryDirectory() as folder:
        fasta = pathlib.Path(folder) / "case.fasta"
        fasta.write_text("".join(f">{name}\n{''.join(rng.choice(symbols, patterns))}\n"
                                 for name in labels))
        alignment = load_alignment(str(fasta), table)
    model = jc69() if n_states == 4 else lg()
    anchors = tuple(trees[walkers:])
    return Case(states, walking, anchors, AnchorTriangle.from_anchors(*anchors),
                alignment, model, table, _leaf_rows(walking[0], alignment, model))


def _time_cuda_kernel(module, factory: str, call: Callable, repeats: int,
                      warmup: int = 1) -> tuple[list, list]:
    """``(warmup, values)``: seconds of the kernels that ``module.factory``
    makes, launch to synchronize, summed over each call of ``call``.

    The arguments are on the device before a timed launch, so the times hold
    the kernels and not the uploads around them.
    """
    from numba import cuda
    calls: list = []
    real = getattr(module, factory)

    class Timed:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, config):
            launch = self.kernel[config]

            def timed(*args):
                cuda.synchronize()
                start = time.perf_counter()
                launch(*args)
                cuda.synchronize()
                calls[-1] += time.perf_counter() - start
            return timed

    setattr(module, factory, lambda *a: Timed(real(*a)))
    try:
        for _ in range(warmup + repeats):
            calls.append(0.0)
            call()
    finally:
        setattr(module, factory, real)
    return calls[:warmup], calls[warmup:]


# -- kernels: the survey primitives -------------------------------------------

_DRAWS = """
@group(0) @binding(0) var<storage, read> states: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= arrayLength(&states)) { return; }
    let w = states[gid.x];
    var state = Xoroshiro(w.xy, w.zw);
    var acc = vec2<u32>(0u);
    for (var k = 0u; k < 1024u; k = k + 1u) { acc = acc ^ xoroshiro_next(&state); }
    out[gid.x] = acc;
}
"""

_KEYS = """
@group(0) @binding(0) var<storage, read> leaves: array<u32>;
@group(0) @binding(1) var<storage, read> order: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> clade: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= WALKERSu) { return; }
    let base = gid.x * NODESu;
    var acc = vec2<u32>(0u);
    for (var i = 0u; i < LEAVESu; i = i + 1u) { clade[base + i] = leaf_value(leaves[i]); }
    for (var i = 0u; i < arrayLength(&order); i = i + 1u) {
        let o = order[i];
        let c = combine_leaf_values(clade[base + o.y], clade[base + o.z]);
        clade[base + o.x] = c;
        acc = acc ^ c;
    }
    out[gid.x] = acc;
}
"""

_SEARCH = """
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= WALKERSu) { return; }
    var acc = 0i;
    for (var q = 0u; q < QUERIESu; q = q + 1u) {
        let at = IN_QUERY + 2u * ((gid.x * 7919u + q) % QUERIESu);
        acc = acc ^ ref_index(vec2<u32>(data[at], data[at + 1u]), IN_TABLE, TABLE_SIZEi);
    }
    out[gid.x] = acc;
}
"""


def _primitive_tree(n_taxa, seed=0):
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.synthetic_trees import random_newick
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    table = TaxonTable()
    tree = read_tree(random_newick(n_taxa, seed), table, from_string=True)
    _set_global_leaf_indices(tree, table)
    order = np.array([(k, tree.left_child[k], tree.right_child[k], 0)
                      for k in list(tree.node_order) + [tree.root]], dtype=np.uint32)
    return tree, order


def _key_table(n_taxa, seed=0):
    rng = np.random.default_rng(seed)
    table = np.unique(rng.integers(0, 2**63, 2 * n_taxa - 3, dtype=np.uint64))
    queries = np.concatenate([table, table[:3] + np.uint64(1)])[:2 * n_taxa]
    return table, queries


def _primitive(name):
    """One survey primitive, each walker folding its results into one word."""
    def run(engine, size, repeats):
        walkers, taxa, _patterns = _WALKERS[size]
        tree, order = _primitive_tree(taxa)
        table, queries = _key_table(taxa)
        work = {"draws": 1024 * walkers, "split_keys": walkers * tree.n_nodes,
                "key_search": walkers * len(queries)}[name]
        params = {"walkers": walkers, "taxa": taxa}
        if engine == "wgsl":
            from hifuku.wgsl.device import run_kernel
            from hifuku.wgsl.library import library
            from hifuku.wgsl.packing import pack, wgsl_offsets
            from hifuku.wgsl.xoroshiro import initial_states
            groups = -(-walkers // 64)
            if name == "draws":
                states = initial_states(walkers, 1).view(np.uint32).reshape(-1, 4)
                args = (library("xoroshiro") + _DRAWS, [states], 8 * walkers, groups)
                extra = {}
            elif name == "split_keys":
                code = (library("splits") + _KEYS).replace("WALKERS", str(walkers)) \
                    .replace("NODES", str(tree.n_nodes)).replace("LEAVES", str(tree.n_leaves))
                args = (code, [tree.global_leaf_indices.astype(np.uint32), order],
                        8 * walkers, groups)
                extra = {"scratch": [8 * walkers * tree.n_nodes]}
            else:
                packed = pack({"table": table, "query": queries})
                code = (library("split_search") + wgsl_offsets(packed, "IN") + _SEARCH) \
                    .replace("WALKERS", str(walkers)).replace("QUERIES", str(len(queries))) \
                    .replace("TABLE_SIZE", str(len(table)))
                args = (code, [packed.words], 4 * walkers, groups)
                extra = {}
            def call():
                run_kernel(*args, **extra)
            yield compile_record(params, call)
            record = measured(params, *time_wgsl(call, repeats), "host")
        else:
            record = measured(params, *time_cuda(_cuda_primitive(name, walkers, tree,
                                                                 order, table, queries),
                                                 repeats), "device")
        yield record
        yield rate(record, "rate", "1/s", work)
    return run


def _cuda_primitive(name, walkers, tree, order, table, queries):
    from numba import cuda
    from numba.cuda.random import create_xoroshiro128p_states

    kernels = _cuda_kernels()
    groups = -(-walkers // 64)
    out = cuda.device_array(walkers, dtype=np.uint64)
    if name == "draws":
        draws = kernels["draws"]
        states = create_xoroshiro128p_states(walkers, seed=1)
        return lambda: draws[groups, 64](states, out)
    if name == "split_keys":
        keys = kernels["keys"]
        leaves = cuda.to_device(tree.global_leaf_indices.astype(np.int32))
        d_order = cuda.to_device(order.astype(np.int32))
        clade = cuda.device_array((walkers, tree.n_nodes), dtype=np.uint64)
        return lambda: keys[groups, 64](leaves, d_order, clade, out)

    search = kernels["search"]
    d_table, d_queries = cuda.to_device(table), cuda.to_device(queries)
    found = cuda.device_array(walkers, dtype=np.int32)
    return lambda: search[groups, 64](d_table, d_queries, found)


for _name in ("draws", "split_keys", "key_search"):
    workload("kernel", _name, ("wgsl", "cuda"))(_primitive(_name))


# -- kernels: the walk's stages -----------------------------------------------

#: Matrices rebuilt at once, from one move's three edges to a pass of walkers'.
_MATRICES = {"smoke": (3, 30), "small": (3, 510), "medium": (3072, 8190),
             "large": (8190, 65534)}


@workload("kernel", "transition_matrices", ("wgsl", "cuda"))
def _transition_matrices(engine, size, repeats):
    for count in _MATRICES[size]:
        yield from _matrices(engine, count, repeats)


def _matrices(engine, count, repeats):
    from hifuku.substitution import jc69, lg
    lengths = np.random.default_rng(0).uniform(0.01, 0.9, count).astype(np.float32)
    for model in (jc69(), lg()):
        S = model.n_states
        params = {"matrices": count, "states": S}
        if engine == "wgsl":
            from hifuku.wgsl.pmat import transition_matrices_ff

            def call():
                transition_matrices_ff(model, lengths)
            yield compile_record(params, call, names=("transition matrices",))
            record = measured(params, *time_wgsl(call, repeats,
                                                 names=("transition matrices",)), "host")
        else:
            from numba import cuda

            rebuild = _cuda_kernels()["rebuild"]
            args = (cuda.to_device(lengths.reshape(1, count)),
                    cuda.device_array((1, count, S, S), dtype=np.float32),
                    cuda.to_device(model.U), cuda.to_device(model.eigvals),
                    cuda.to_device(model.inv_sqrt_pi), cuda.to_device(model.sqrt_pi), S)
            record = measured(params, *time_cuda(
                lambda: rebuild[-(-count // 64), 64](*args), repeats), "device")
        yield record


def _stage_records(params, calls, names: dict):
    """One record per stage, and their total, from ``time_wgsl`` per stage."""
    totals = None
    for stage, kernel in names.items():
        warm, values = calls[kernel]
        yield measured({**params, "stage": stage}, warm, values, "host")
        totals = values if totals is None else [a + b for a, b in zip(totals, values)]
    warm_total = [sum(calls[k][0][0] for k in names.values())]
    yield measured({**params, "stage": "total"}, warm_total, totals, "host")


def _per_kernel(call, repeats, names):
    """``{kernel: (warmup, values)}`` from one series of calls, each kernel's
    time read from the same calls."""
    calls = wgsl_records(call, 1 + repeats)
    series = {name: [sum(r.run_s for r in records if r.name == name)
                     for records in calls] for name in names}
    return {name: (v[:1], v[1:]) for name, v in series.items()}


#: The kernels of one walker_fitness call, by the stage name of their records.
_FITNESS_KERNELS = {"orders": "walker orders", "matrices": "transition matrices",
                    "peel": "walker peel", "product": "walker product"}


@workload("kernel", "walker_fitness", ("wgsl",))
def _walker_fitness(engine, size, repeats):
    from hifuku.wgsl.walker import walker_fitness
    walkers, taxa, patterns = _WALKERS[size]
    for n_states in (4, 20):
        c = _case(walkers, taxa, patterns, n_states)
        names = _FITNESS_KERNELS
        calls = _per_kernel(lambda: walker_fitness(c.states, c.leaf_rows, c.alignment,
                                                   c.model), repeats, names.values())
        yield from _stage_records({"walkers": walkers, "taxa": taxa,
                                   "patterns": int(c.alignment.patterns.shape[1]),
                                   "states": n_states}, calls, names)


@workload("kernel", "walker_placement", ("wgsl",))
def _walker_placement(engine, size, repeats):
    from hifuku.wgsl.placement import chart_data, walker_placement
    walkers, taxa, patterns = _WALKERS[size]
    c = _case(walkers, taxa, patterns)
    chart = chart_data(c.trees[0], c.anchors, c.triangle)
    names = {"orders": "walker orders", "placement": "walker placement"}
    calls = _per_kernel(lambda: walker_placement(c.states, chart), repeats, names.values())
    yield from _stage_records({"walkers": walkers, "taxa": taxa}, calls, names)


def _evaluation_seconds(records) -> float:
    """The WGSL stages of one evaluation, with the post-order counted once.

    The fitness and the placement each order the trees, where the CUDA
    kernel orders each tree once, so only the first post-order counts.
    """
    total, ordered = 0.0, False
    for r in records:
        if r.name == "walker orders":
            if ordered:
                continue
            ordered = True
        if r.name in (*_FITNESS_KERNELS.values(), "walker placement"):
            total += r.run_s
    return total


@workload("kernel", "walker_evaluation", ("wgsl", "cuda"))
def _walker_evaluation(engine, size, repeats):
    """A walker's fitness and its place on the chart, from its tree.

    The CUDA engine does both in one kernel; the WGSL engine's stages are
    summed, the post-order counted once.
    """
    walkers, taxa, patterns = _WALKERS[size]
    c = _case(walkers, taxa, patterns)
    params = {"walkers": walkers, "taxa": taxa,
              "patterns": int(c.alignment.patterns.shape[1])}
    if engine == "wgsl":
        from hifuku.wgsl.placement import chart_data, walker_placement
        from hifuku.wgsl.walker import walker_fitness
        chart = chart_data(c.trees[0], c.anchors, c.triangle)

        def both():
            walker_fitness(c.states, c.leaf_rows, c.alignment, c.model)
            walker_placement(c.states, chart)
        series = [_evaluation_seconds(records)
                  for records in wgsl_records(both, 1 + repeats)]
        yield measured(params, series[:1], series[1:], "host")
    else:
        import hifuku.gpu_walk as gpu_walk
        yield measured(params, *_time_cuda_kernel(
            gpu_walk, "_eval_kernel_for",
            lambda: gpu_walk.evaluate_gpu(c.trees, *c.anchors, c.alignment, c.model,
                                          c.triangle, c.table), repeats), "device")


#: Steps of the moves workload.
_MOVE_STEPS = {"smoke": 4, "small": 16, "medium": 32, "large": 32}


@workload("kernel", "walker_moves", ("wgsl",))
def _walker_moves(engine, size, repeats):
    """The moves alone; the CUDA walk kernel also evaluates every step, so its
    comparison is the walk_pass workload."""
    from hifuku.params import ArchiveParams
    from hifuku.wgsl.moves import walk_moves
    from hifuku.wgsl.xoroshiro import initial_states
    walkers, taxa, patterns = _WALKERS[size]
    steps = _MOVE_STEPS[size]
    c = _case(walkers, taxa, patterns)
    rng = initial_states(walkers, 3)
    params = ArchiveParams()
    yield measured({"walkers": walkers, "taxa": taxa, "steps": steps}, *time_wgsl(
        lambda: walk_moves(c.states, rng, steps, params), repeats,
        names=("walker moves",)), "host")


# -- kernels: the elite pool --------------------------------------------------

#: Candidates per batch, and the cells they fall on.
_POOL = {"smoke": (64, 256), "small": (512, 4096), "medium": (2048, 4096),
         "large": (8192, 4096)}


def _pool_batch(rng, n, state_dim, cells):
    niches = rng.integers(0, cells, n).astype(np.int32)
    fits = (-5000.0 + rng.standard_normal(n) * 20.0).astype(np.float32)
    states = rng.standard_normal((n, state_dim)).astype(np.float32)
    # Each place: a residual, then chart coordinates.
    places = np.column_stack([rng.uniform(0.0, 0.3, n), rng.uniform(-0.5, 1.5, (n, 2))])
    return niches, fits, states, places


def _pool(engine, size, repeats, which):
    n, cells = _POOL[size]
    walkers, taxa, _patterns = _WALKERS[size]
    sdim = 4 * (2 * taxa - 1)
    rng = np.random.default_rng(0)
    params = {"candidates": n, "taxa": taxa, "cells": cells}
    uploads: list = []
    moves = rng.integers(0, 4, n).astype(np.int32)
    flags = np.zeros(n, np.int32)
    parents = np.zeros(-(-n // 4), np.int32)
    if engine == "wgsl":
        from hifuku.wgsl.archive import WgslArchive
        arch = WgslArchive(n_niche=cells + 1, capacity=cells, state_dim=sdim, n_cand=n)
        batches = [_pool_batch(rng, n, sdim, cells) for _ in range(repeats + 1)]
        it = iter(batches)

        def place():
            start = time.perf_counter()
            arch.write_candidates(*next(it))
            queue = arch.resident.device.queue
            queue.submit([])                  # finish the upload before the timing
            queue.on_submitted_work_done_sync()
            uploads.append(time.perf_counter() - start)
            arch.resident.run(arch.placement_steps(cells))

        def tally():
            arch.resident.run([arch.tally_step(parents, 4, 64, -4900.0, 20.0)])

        arch.place_candidates(*batches[0], sink=cells)
        if which == "tally":
            # The fields go up once, before the timing, as the CUDA tally's
            # inputs are on the device before its timing.
            arch.write_tally_fields(moves, flags, batches[0][1])
            queue = arch.resident.device.queue
            queue.submit([])
            queue.on_submitted_work_done_sync()
        # One submission each; its record holds the whole placement or tally.
        record = measured(params, *time_wgsl(place if which == "place" else tally,
                                             repeats), "host")
        arch.resident.release()
    else:
        from numba import cuda

        from hifuku import gpu_archive as ga
        dev = ga.new_device_archive(cells + 1, cells, sdim)
        slot = cuda.device_array(n, np.int32)
        out = cuda.device_array(n, np.int32)
        gain = cuda.device_array(n, np.int64)
        batch = [cuda.to_device(a) for a in _pool_batch(rng, n, sdim, cells)]
        d_moves, d_flags = cuda.to_device(moves), cuda.to_device(flags)
        d_parents = cuda.to_device(parents)

        def fresh():
            # A new batch for each placement, as on the WGSL engine, on the
            # device before the timing.
            host = _pool_batch(rng, n, sdim, cells)
            start = time.perf_counter()
            batch[:] = [cuda.to_device(a) for a in host]
            cuda.synchronize()
            uploads.append(time.perf_counter() - start)

        def place():
            ga.place_candidates(dev, *batch, slot, cells, cand_outcome=out, cand_gain=gain)

        def tally():
            ga.tally_moves[-(-n // 128), 128](
                d_moves, d_flags, out, gain, batch[1], batch[0], d_parents,
                np.int32(4), np.int32(64), np.float64(-4900.0), np.float64(20.0),
                dev["stat_moves"])
        place()
        if which == "place":
            record = measured(params, *time_cuda(place, repeats, before=fresh), "device")
        else:
            record = measured(params, *time_cuda(tally, repeats), "device")
    yield record
    if which == "place":
        # The batch's upload, timed apart from the placement.
        yield measured(params, uploads[:1], uploads[1:], "wall",
                       metric="upload_seconds")


@workload("kernel", "pool_placement", ("wgsl", "cuda"))
def _pool_placement(engine, size, repeats):
    yield from _pool(engine, size, repeats, "place")


@workload("kernel", "move_tally", ("wgsl", "cuda"))
def _move_tally(engine, size, repeats):
    yield from _pool(engine, size, repeats, "tally")


# -- engines ------------------------------------------------------------------

#: Taxa and alignment sites of the likelihood workload.
_LIKELIHOOD = {"smoke": (16, 100), "small": (64, 1000), "medium": (256, 1000),
               "large": (1024, 1000)}


@workload("engine", "likelihood", ("cpu", "cuda", "wgsl"))
def _likelihood(engine, size, repeats):
    """The log-likelihood of one tree, the whole call, transfers included."""
    from hifuku.alignment import load_alignment
    from hifuku.substitution import gtr, lg
    from hifuku.synthetic_trees import random_newick
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    taxa, sites = _LIKELIHOOD[size]
    for n_states, model in ((4, gtr(np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.8]),
                                    np.array([0.3, 0.2, 0.25, 0.25]))), (20, lg())):
        rng = np.random.default_rng(taxa + 1)
        table = TaxonTable()
        tree = read_tree(random_newick(taxa, taxa), table, from_string=True)
        with tempfile.TemporaryDirectory() as folder:
            fasta = pathlib.Path(folder) / "likelihood.fasta"
            fasta.write_text("".join(
                f">t{i}\n{''.join(rng.choice(list(_SYMBOLS[n_states]), sites))}\n"
                for i in range(taxa)))
            aln = load_alignment(str(fasta), table)
        if engine == "cpu":
            from hifuku.pruning import log_likelihood as call
        elif engine == "cuda":
            from hifuku.gpu_pruning import log_likelihood_gpu as call
        else:
            from hifuku.wgsl.likelihood import log_likelihood as call
        params = {"taxa": taxa, "patterns": int(aln.patterns.shape[1]), "states": n_states}
        yield measured(params, *time_host(lambda: call(tree, aln, model), repeats), "wall")


def _context(c: Case):
    from hifuku.backend import RunContext
    return RunContext(anchors=c.anchors, alignment=c.alignment, model=c.model,
                      start_trees=list(c.trees), triangle=c.triangle,
                      taxon_table=c.table)


def _device_backend(engine):
    if engine == "cuda":
        from hifuku.gpu_backend import CudaBackend
        return CudaBackend()
    if engine == "wgsl":
        from hifuku.wgsl.backend import WgslBackend
        return WgslBackend()
    from hifuku.cpu_backend import CpuBackend
    return CpuBackend()


#: Steps per walker in a pass.
_PASS_STEPS = 4


@workload("engine", "walk_pass", ("wgsl", "cuda"))
def _walk_pass(engine, size, repeats):
    """One survey pass through the engine's own backend: draw the parents,
    walk, place and tally, and wait for the device."""
    import warnings

    from hifuku.params import ArchiveParams
    walkers, taxa, patterns = _WALKERS[size]
    c = _case(walkers, taxa, patterns)
    backend = _device_backend(engine)
    params = ArchiveParams(cell=0.02, n_iters=walkers * _PASS_STEPS * (repeats + 2),
                           seed=0, n_walkers=walkers, walk_steps=_PASS_STEPS,
                           checkpoint_every=walkers * _PASS_STEPS, logl_margin=1.0e9,
                           force_full_run=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        handle = backend.prepare(_context(c), params)
        backend.seed(handle)
        backend.sync()
        keys = backend.read_keys(handle, 0)
        backend.read_stats(handle)

        def one_pass():
            backend.submit_batch(handle, keys, walkers * _PASS_STEPS, float("-inf"))
            backend.sync()
        record = measured({"walkers": walkers, "taxa": taxa, "steps": _PASS_STEPS,
                           "patterns": int(c.alignment.patterns.shape[1])},
                          *time_host(one_pass, repeats), "wall")
    yield record
    yield rate(record, "variations", "1/s", walkers * _PASS_STEPS)
    if engine == "wgsl":
        yield _longest_dispatch(handle, record["params"], repeats)


def _longest_dispatch(handle, params: dict, repeats: int) -> dict:
    """The longest single dispatch of a WGSL pass, and its stage.

    A browser and the Windows driver stop a GPU task that runs for about two
    seconds.  Each dispatch of the pass runs here in a submission of its own,
    so each value is the longest of one pass, with the cost of a submission.
    """
    from hifuku.wgsl.device import profiling
    walk, M = handle.walk, handle.walk.M
    slots = np.resize(handle.known_slot, M).astype(np.int32)
    niches = np.resize(handle.known_niche, M).astype(np.int32)
    series, worst = [], (0.0, "")
    for _ in range(1 + repeats):
        with profiling() as records:
            for step in walk.pass_steps(slots, niches, float("-inf"), float("-inf"),
                                        float("inf")):
                walk.resident.run([step])
        top = max(records, key=lambda r: r.run_s)
        series.append(top.run_s)
        worst = max(worst, (top.run_s, top.name))
    return measured({**params, "stage": worst[1]}, series[:1], series[1:], "host",
                    metric="longest_dispatch", unit="s")


# -- surveys ------------------------------------------------------------------

#: The variation budget of the survey workload.
_BUDGET = {"smoke": 256, "small": 4096, "medium": 16384, "large": 65536}

#: The most timed seeds a CPU survey runs.
_CPU_SEEDS = 2


def _survey_plan(engine: str, budget: int, checkpoint: int, repeats: int):
    """The budget of each survey and the number of timed seeds.

    A GPU engine runs the whole budget on every seed.  The CPU engine costs
    about a millisecond per variation at size small and some tens of
    milliseconds at medium, and its time per checkpoint holds to about 1%
    across the checkpoints of a survey and across seeds.  A CPU survey
    therefore runs one checkpoint on at most two timed seeds, which gives
    its rate as closely as the full budget would.
    """
    if engine != "cpu":
        return budget, repeats
    return min(budget, checkpoint), min(repeats, _CPU_SEEDS)


@workload("survey", "survey", ("cpu", "cuda", "wgsl"))
def _survey(engine, size, repeats):
    """Whole surveys, one per seed: the time per variation and per checkpoint,
    and what a reader compares (niches, best, range, improvements, proposals,
    landscape rows).

    Two datasets: random walkers and alignment of the preset's size, and the
    three synthetic genes with their neighbor-joining anchors, whose chart has
    a real likelihood landscape.  Seed 0 is the warm-up; seeds 1 to
    ``repeats`` are timed.  The CPU engine runs a shorter survey on fewer
    seeds (see ``_survey_plan``), so what its surveys find does not compare
    with the GPU engines' results.
    """
    walkers, taxa, patterns = _WALKERS[size]
    walkers = min(walkers, 256)
    c = _case(walkers, taxa, patterns)
    budget = _BUDGET[size]
    datasets = (("random", _context(c), {"taxa": taxa,
                                          "patterns": int(c.alignment.patterns.shape[1])}),
                ("synthetic_2d", *_synthetic_context()))
    for dataset, ctx, sizes in datasets:
        yield from _surveys(engine, ctx, {"dataset": dataset, **sizes}, walkers,
                            budget, repeats)


def _synthetic_context():
    """Gene A on the chart of the three synthetic genes, and its sizes."""
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.backend import RunContext
    from hifuku.nj import nj_tree
    from hifuku.substitution import jc69
    from hifuku.taxa import TaxonTable
    folder = (pathlib.Path(__file__).resolve().parents[1] / "studies" / "synthetic-2d"
              / "results_alignments" / "20261211T083210Z")
    table = TaxonTable()
    alns = {g: load_alignment(str(folder / f"gene{g}.fasta"), table) for g in "ABC"}
    anchors = tuple(nj_tree(alns[g], table) for g in "ABC")
    ctx = RunContext(anchors=anchors, alignment=alns["A"], model=jc69(),
                     start_trees=[anchors[0]],
                     triangle=AnchorTriangle.from_anchors(*anchors), taxon_table=table)
    return ctx, {"taxa": anchors[0].n_leaves, "patterns": int(alns["A"].patterns.shape[1])}


def _surveys(engine, ctx, sizes: dict, walkers: int, budget: int, repeats: int):
    import warnings

    from hifuku.constants import MOVE_COUNTERS
    from hifuku.driver import run_survey
    from hifuku.params import ArchiveParams
    checkpoint = walkers * _PASS_STEPS * 4
    budget, repeats = _survey_plan(engine, budget, checkpoint, repeats)
    base = {**sizes, "walkers": walkers, "steps": _PASS_STEPS, "budget": budget,
            "checkpoint_every": checkpoint,
            "warmup_seed": 0, "seeds": list(range(1, 1 + repeats))}
    runs = []
    for seed in range(1 + repeats):            # the first survey is the warm-up
        params = ArchiveParams(cell=0.02, n_iters=budget, seed=seed, n_walkers=walkers,
                               walk_steps=_PASS_STEPS, checkpoint_every=checkpoint,
                               logl_margin=30.0, force_full_run=True)
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_survey(_device_backend(engine), ctx, params, monitor=False)
        runs.append((time.perf_counter() - start, result))
    warm, timed = runs[:1], runs[1:]

    def series(read):
        return [read(w) for w in warm], [read(r) for r in timed]

    def fits(r):
        return [r[1].archive.elites[k].logL for k in r[1].archive.keys]
    improved = MOVE_COUNTERS.index("improved")
    # The driver's checkpoint time is GPU time between CUDA events on the CUDA
    # engine.  The WGSL and CPU engines measure no device time, so the driver
    # takes the elapsed time of the whole call, host work included.
    timing = {"cuda": "events", "wgsl": "wall", "cpu": "wall"}[engine]
    yield measured(base, *series(lambda r: r[0] / budget), "wall",
                   metric="seconds_per_variation", unit="s")
    # The phases of the survey, timed the same way on every engine.  The
    # illumination is the work that grows with a survey; the setup (the
    # engine's preparation and the seed) is a fixed cost.
    yield measured(base, *series(lambda r: r[1].phase_seconds["illumination"] / budget),
                   "wall", metric="illumination_seconds_per_variation", unit="s")
    yield measured(base, *series(lambda r: r[1].phase_seconds["setup"]), "wall",
                   metric="setup_seconds", unit="s")
    yield measured(base, *series(lambda r: float(np.mean(r[1].checkpoint_seconds))),
                   timing, metric="seconds_per_checkpoint", unit="s")
    # The rest are what the surveys found, not times.
    yield measured(base, *series(lambda r: r[1].archive.n_filled), None,
                   metric="niches", unit="count")
    yield measured(base, *series(lambda r: max(fits(r))), None,
                   metric="best_log_likelihood", unit="nat")
    yield measured(base, *series(lambda r: max(fits(r)) - min(fits(r))), None,
                   metric="elite_range", unit="nat")
    yield measured(base, *series(lambda r: int(r[1].moves[..., improved].sum())),
                   None, metric="improvements", unit="count")
    proposals = MOVE_COUNTERS.index("proposals")
    yield measured(base, *series(lambda r: int(r[1].moves[..., proposals].sum())),
                   None, metric="proposals", unit="count")
    yield measured(base, *series(lambda r: len(r[1].landscape)), None,
                   metric="landscape_rows", unit="count")


def _web_export():
    """``scripts/web_export.py``, which holds the browser page's survey."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("hifuku_web_export_for_bench",
                                                  _CHECKOUT / "scripts" / "web_export.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@workload("survey", "app_survey", ("wgsl",))
def _app_survey(engine, size, repeats):
    """The survey that the browser page runs, at the device's own limits, as
    the page runs it: gene B of the synthetic example, seed 0, with the walker
    count that the walker probe chooses for the device, at most 512.  The
    probe runs in the warm-up, and its result is cached.  The browser benchmark
    times the
    same survey, so a browser's run and a native run of one device compare,
    and so do phones and computers of the same walker count, which is
    recorded.  The survey is the same at every size; the first is the
    warm-up."""
    import warnings

    from hifuku.driver import run_survey
    from hifuku.wgsl.backend import WgslBackend
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_, task, _framework = _web_export().app_task()
    runs = []
    for _ in range(1 + repeats):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = time.perf_counter()
            result = run_survey(WgslBackend(), run_.context(task), run_.params, monitor=False)
            runs.append((time.perf_counter() - start, result))
    variations = int(runs[0][1].history[-1][0])
    params = {"example": "synthetic_2d", "gene": task.gene, "seed": 0,
              "variations": variations, "limits": "adapter",
              "walkers": int(runs[0][1].params.n_walkers)}

    def series(read):
        return [read(r) for r in runs[:1]], [read(r) for r in runs[1:]]
    yield measured(params, *series(lambda r: r[0] / variations), "wall",
                   metric="seconds_per_variation", unit="s")
    yield measured(params, *series(lambda r: r[1].phase_seconds["illumination"] / variations),
                   "wall", metric="illumination_seconds_per_variation", unit="s")
    yield measured(params, *series(lambda r: r[1].phase_seconds["setup"]), "wall",
                   metric="setup_seconds", unit="s")
    yield measured(params, *series(lambda r: float(np.mean(r[1].checkpoint_seconds))),
                   "wall", metric="seconds_per_checkpoint", unit="s")
    yield measured(params, *series(lambda r: r[1].archive.n_filled), None,
                   metric="niches", unit="count")


# -- the problem classes -------------------------------------------------------

#: The simulated problem classes, one folder each: a named run of the study
#: benchmark-classes.
CLASSES = (_CHECKOUT / "studies" / "benchmark-classes" / "results_classes"
           / "20261209T064731Z")
_CLASS_NAME = re.compile(r"^(dna|protein)-(\d+)taxa-(\d+)sites$")


@dataclasses.dataclass
class ClassSettings:
    """How far each class runs.

    A class runs until its survey has made ``horizon`` variations or its time
    cap has passed.  The CPU engine has caps of its own, shorter ones: it is
    the reference for users with no GPU, not the subject of the benchmark, and
    a large class would otherwise take most of a run.  A class whose first
    checkpoint is predicted to take more than ``skip_factor`` times its cap
    does not run (:func:`predicted_first_checkpoint`).
    """

    horizon: int = 60000
    class_cap: float = 30.0
    run_cap: float = 1200.0
    cpu_class_cap: float = 10.0
    cpu_run_cap: float = 180.0
    skip_factor: float = 2.0
    classes: tuple = ()

    def caps(self, engine: str) -> tuple:
        """``(class cap, run cap)`` in seconds for ``engine``."""
        if engine == "cpu":
            return self.cpu_class_cap, self.cpu_run_cap
        return self.class_cap, self.run_cap


#: The settings of this invocation; ``main`` sets them from the command line.
CLASS_SETTINGS = ClassSettings()


def problem_classes(folder=CLASSES, chosen: Iterable[str] = ()) -> list:
    """The classes in ``folder`` as ``(name, data, taxa, sites)``, smallest
    first: by taxa times sites, a protein class counting as five times a DNA
    class of the same size.  ``chosen`` keeps the classes whose name starts
    with any of its entries (``dna``, ``protein-64taxa``)."""
    out = []
    for path in pathlib.Path(folder).iterdir():
        m = _CLASS_NAME.match(path.name)
        if m and path.is_dir():
            name, data, taxa, sites = path.name, m[1], int(m[2]), int(m[3])
            if not chosen or any(name.startswith(c) for c in chosen):
                out.append((name, data, taxa, sites))
    return sorted(out, key=lambda c: (c[2] * c[3] * (5 if c[1] == "protein" else 1), c[0]))


def class_context(name: str, folder=CLASSES):
    """The survey of a class: its alignment on the chart of its three trees,
    starting from the neighbor-joining tree of the alignment."""
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.backend import RunContext
    from hifuku.nj import nj_tree
    from hifuku.substitution import jc69, lg
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    import warnings
    path = pathlib.Path(folder) / name
    table = TaxonTable()
    alignment = load_alignment(str(next(path.glob("alignment.*"))), table)
    anchors = tuple(read_tree(str(path / f), table)
                    for f in ("base.nwk", "anchorB.nwk", "anchorC.nwk"))
    # The start tree only starts the survey; a warning about how well the
    # alignment supports it says nothing about the benchmark.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = nj_tree(alignment, table)
    return RunContext(anchors=anchors, alignment=alignment,
                      model=lg() if name.startswith("protein") else jc69(),
                      start_trees=[start],
                      triangle=AnchorTriangle.from_anchors(*anchors), taxon_table=table)


def predicted_first_checkpoint(done: list, data: str, taxa: int, sites: int):
    """Seconds the first checkpoint of a class is predicted to take, from the
    classes of the same data type already measured, or None before there are
    any.

    The rate of the largest class measured is scaled by taxa times sites and
    multiplied by the checkpoint interval it ran with.  The largest class is
    the nearest in regime: a small class leaves a GPU mostly idle, and its
    rate per taxon per site would predict a large class many times too slow.
    The cost of a variation grows no faster than taxa times sites, so the
    prediction errs long, the safe side for a guard against a class that
    would not finish.
    """
    same = [d for d in done if d["data"] == data and d.get("rate")]
    if not same:
        return None
    nearest = max(same, key=lambda d: (d["taxa"] * d["sites"], d["rate"]))
    return (nearest["rate"] * taxa * sites / (nearest["taxa"] * nearest["sites"])
            * nearest["checkpoint_every"])


def _wgsl_fits(ctx) -> str | None:
    """Why the WGSL engine cannot hold one walker of this class, or None."""
    from hifuku.wgsl.backend import _walker_bytes
    from hifuku.wgsl.device import storage_limit
    need = max(_walker_bytes(ctx, 1).values())
    limit = storage_limit()
    if need > limit:
        return (f"one walker needs {need} bytes in one storage binding, and this "
                f"device's binding holds {limit}")
    return None


def class_survey(engine: str, ctx, horizon: int, cap: float) -> dict:
    """Run the survey of one class, and return its time-to-variations curve.

    The survey runs in two calls of ``run_survey``, with the engine's own
    defaults.  The first makes one checkpoint, which measures the setup and
    the early rate.  The second resumes it with the budget that reaches
    ``horizon`` or fills the rest of ``cap`` at the early rate, whichever is
    smaller.  Times run from the start of the class.

    The curve comes from the driver's own timing: a call's start, its setup,
    and the running sum of its checkpoints' seconds, which the driver measures
    as the device's work (or, on the CPU engine, as each chunk's call).  A
    monitor's clock would not do: the driver reads each checkpoint while the
    next chunk runs, and a read that waits for the device makes a monitor see
    one chunk late.  The curve costs nothing beyond the survey.
    """
    import warnings

    from hifuku.driver import run_survey
    from hifuku.params import ArchiveParams
    curve = []
    began = time.perf_counter()

    def call(n_iters, resume=None):
        backend = _device_backend(engine)
        params = ArchiveParams.resolve(backend.caps.defaults, {
            "n_iters": n_iters, "seed": 0, "force_full_run": True})
        start = time.perf_counter() - began
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_survey(backend, ctx, params, monitor=False, resume=resume)
        done = curve[-1][0] if curve else 0
        at = start + float(result.phase_seconds["setup"])
        every = int(result.params.checkpoint_every)
        for k, seconds in enumerate(result.checkpoint_seconds, start=1):
            at += float(seconds)
            curve.append((done + k * every, at))
        return result

    first = call(1)
    v1, t1 = curve[-1]
    fitted = first.params
    every = int(fitted.checkpoint_every)
    setup = float(first.phase_seconds["setup"])
    early = (t1 - setup) / v1
    # A budget is made in whole checkpoints: up to the horizon, so that the
    # curve reaches it, and down to the cap, so that the class stays inside it.
    to_horizon = -(-max(horizon - v1, 0) // every) * every
    to_cap = int((cap - t1) / early) // every * every if early > 0 else to_horizon
    budget = min(to_horizon, to_cap)
    if budget >= every:
        call(budget, first.snapshot)
    return {"curve": curve, "setup": setup, "walkers": int(fitted.n_walkers),
            "checkpoint_every": every,
            "outcome": "horizon" if curve[-1][0] >= horizon else "capped"}


def warm_rate(curve: list) -> float | None:
    """Seconds per variation over the warm checkpoints (all after the
    first), or None with fewer than two of them."""
    warm = curve[1:]
    if len(warm) < 2:
        return None
    v, t = np.array(warm, dtype=np.float64).T
    return float(np.polyfit(v, t, 1)[0])


def warm_engine(engine: str, classes: list) -> None:
    """Run one untimed checkpoint of the smallest class of each data type.

    An engine compiles its kernels at its first survey of each state count;
    the CUDA engine takes about 4 s on an NVIDIA GB10.  A class that included
    that time would take its early rate from it and stop far short of its
    horizon.  ``classes`` is in the order of :func:`problem_classes`, smallest
    first.  A class that fails here fails again when it is timed, and is
    recorded there.
    """
    seen = set()
    for name, data, _taxa, _sites in classes:
        if data in seen:
            continue
        seen.add(data)
        try:
            ctx = class_context(name)
            if engine == "wgsl" and _wgsl_fits(ctx) is not None:
                continue
            class_survey(engine, ctx, horizon=1, cap=float("inf"))
        except Exception:  # noqa: BLE001 - the timed survey records the failure
            continue


@workload("survey", "classes", ("wgsl", "cuda", "cpu"), default=True)
def _classes(engine, size, repeats):
    """The time-to-variations curve of every problem class in
    :data:`CLASSES`, smallest first, within the caps of
    :data:`CLASS_SETTINGS`.

    Each class yields one record: ``values`` are the times (s, from the start
    of the class) at its checkpoints, and ``params.checkpoint_variations`` the variations
    made by each.  A class that does not fit, is predicted beyond reach, or
    comes after the run's cap yields a ``skipped`` record with the reason.
    ``size`` and ``repeats`` do not apply: every class is surveyed once.
    """
    settings = CLASS_SETTINGS
    class_cap, run_cap = settings.caps(engine)
    classes = list(problem_classes(chosen=settings.classes))
    warm_engine(engine, classes)
    began = time.perf_counter()
    done = []
    for name, data, taxa, sites in classes:
        params = {"class": name, "data": data, "taxa": taxa, "sites": sites,
                  "horizon": settings.horizon, "class_cap_seconds": class_cap}
        base = {"metric": "time_to_variations", "unit": "s", "timing": "wall",
                "values": [], "warmup": []}
        left = run_cap - (time.perf_counter() - began)
        if left < class_cap:
            yield {**base, "params": {**params, "outcome": "run capped"},
                   "status": "skipped", "reason": f"the run's cap of {run_cap:.0f} s was reached"}
            continue
        predicted = predicted_first_checkpoint(done, data, taxa, sites)
        if predicted is not None and predicted > settings.skip_factor * class_cap:
            yield {**base, "params": {**params, "outcome": "beyond reach"}, "status": "skipped",
                   "reason": f"its first checkpoint is predicted to take {predicted:.0f} s, "
                             f"past {settings.skip_factor:g} times the class cap of "
                             f"{class_cap:.0f} s"}
            continue
        print(f"\n{'':>11} {name:<28}", end="", flush=True, file=sys.stderr)
        # One class that fails is recorded and the run goes on with the next.
        try:
            ctx = class_context(name)
            params["patterns"] = int(ctx.alignment.patterns.shape[1])
            why = _wgsl_fits(ctx) if engine == "wgsl" else None
            if why is not None:
                print(" does not fit", end="", flush=True, file=sys.stderr)
                yield {**base, "params": {**params, "outcome": "does not fit"},
                       "status": "skipped", "reason": f"does not fit: {why}"}
                continue
            result = class_survey(engine, ctx, settings.horizon, class_cap)
        except Exception as exc:  # noqa: BLE001 - recorded, and the run goes on
            message = f"{type(exc).__name__}: {exc}"
            fits = isinstance(exc, MemoryError) or "OutOfMemory" in type(exc).__name__ or (
                isinstance(exc, ValueError) and "bytes" in str(exc))
            print(f" {'does not fit' if fits else 'error'}", end="", flush=True, file=sys.stderr)
            if fits:
                yield {**base, "params": {**params, "outcome": "does not fit"},
                       "status": "skipped", "reason": f"does not fit: {message}"}
            else:
                yield {**base, "params": {**params, "outcome": "error"},
                       "status": "error", "reason": message}
            continue
        v, t = zip(*result["curve"])
        rate = warm_rate(result["curve"])
        # A class capped early may have no warm rate; its rate after the setup
        # still informs the guard, and the slowest classes matter most to it.
        overall = (t[-1] - result["setup"]) / v[-1]
        done.append({"data": data, "taxa": taxa, "sites": sites,
                     "rate": rate if rate is not None else overall,
                     "checkpoint_every": result["checkpoint_every"]})
        print(f" {v[-1]:>7} variations in {t[-1]:6.1f} s ({result['outcome']})",
              end="", flush=True, file=sys.stderr)
        yield {**base, "values": list(t),
               "params": {**params, "outcome": result["outcome"],
                          "checkpoint_variations": list(v),
                          "setup_seconds": result["setup"], "walkers": result["walkers"],
                          "checkpoint_every": result["checkpoint_every"],
                          "warm_seconds_per_variation": rate}}


# -- halting surveys ------------------------------------------------------------

def halting_name(tau: float, seed: int) -> str:
    return f"tau{tau:g}-seed{seed}"


def halting_result_path(name: str, tau: float, seed: int, out) -> pathlib.Path:
    """The finished result of a halting survey of class ``name``, in the
    folder ``out`` of a halting run."""
    return pathlib.Path(out) / name / f"{halting_name(tau, seed)}.json"


def halting_work_path(name: str, tau: float, seed: int, work) -> pathlib.Path:
    """The state of an unfinished halting survey of class ``name``, in the
    folder ``work``."""
    return pathlib.Path(work) / name / f"{halting_name(tau, seed)}.pkl"


def _write_atomically(path: pathlib.Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so that a kill leaves the old file or the
    new one, never a part of either."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with open(temporary, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _device_name(engine: str) -> str | None:
    if engine == "wgsl":
        return (_adapter() or {}).get("device")
    if engine == "cuda":
        return (_cuda_device() or {}).get("name")
    from hifuku.system import cpu_model
    return cpu_model()


def halting_survey(name: str, engine: str, seed: int, tau: float, max_variations: int,
                   max_hours: float, segment_minutes: float, folder, work,
                   say=print) -> dict:
    """Run, or carry on, the halting survey of one class and seed, and return
    its result once it has halted or reached a cap.

    The survey runs until the QD-score rule halts it at ``tau``, with the
    engine's defaults, in segments of about ``segment_minutes``: each segment
    is one call of ``run_survey`` resuming the last.  After each segment the
    survey's state (its snapshot and what has been measured) is written,
    atomically, to its work file, so a kill loses at most the segment in
    progress, and the next call carries on from the last segment.  The driver
    fits the walker count and the checkpoint interval once, against the whole
    budget ``max_variations`` (:func:`hifuku.driver.fit_survey`), and every
    segment keeps them.  A survey that has not halted by ``max_variations``
    or ``max_hours`` of survey time is done, as not halted.

    Raises
    ------
    ValueError
        If the work file holds a survey made with other settings.
    """
    import pickle
    import warnings

    from hifuku.driver import fit_survey, run_survey
    from hifuku.params import ArchiveParams
    ctx = class_context(name, folder)
    backend = _device_backend(engine)
    asked = ArchiveParams.resolve(backend.caps.defaults, {
        "n_iters": max_variations, "seed": seed, "qd_tau": tau,
        "halt_rule": "qd_score", "halt": True, "force_full_run": False})
    fitted = fit_survey(backend, ctx, asked)
    settings = {"class": name, "engine": engine, "seed": seed, "tau": tau,
                "max_variations": max_variations, "walkers": int(fitted.n_walkers),
                "checkpoint_every": int(fitted.checkpoint_every)}
    path = halting_work_path(name, tau, seed, work)
    if path.exists():
        state = pickle.loads(path.read_bytes())
        if state["settings"] != settings:
            raise ValueError(
                f"{path} holds a survey made with {state['settings']}, not "
                f"{settings}; remove it to begin again")
        say(f"carrying on from {state['variations']} variations, "
            f"{state['seconds']:.0f} s of survey time")
    else:
        state = {"settings": settings, "snapshot": None, "variations": 0, "seconds": 0.0,
                 "segments": []}
    every = settings["checkpoint_every"]
    result = None
    while True:
        rate = (state["seconds"] / state["variations"]) if state["variations"] else None
        left = max_variations - state["variations"]
        if rate is None:
            budget = every                       # one checkpoint, to measure the rate
        else:
            budget = int(segment_minutes * 60 / rate) // every * every
        budget = max(every, min(budget, -(-left // every) * every))
        params = dataclasses.replace(fitted, n_iters=budget)
        begun = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_survey(_device_backend(engine), ctx, params, monitor=False,
                                resume=state["snapshot"])
        seconds = time.perf_counter() - begun
        state["snapshot"] = result.snapshot
        state["variations"] = int(result.snapshot.variations)
        state["seconds"] += seconds
        state["segments"].append({"variations": state["variations"], "seconds": seconds})
        state["halted"] = bool(result.halted)
        state["halt_iter"] = int(result.halt_iter)
        _write_atomically(path, pickle.dumps(state))
        say(f"segment {len(state['segments'])}: {state['variations']} variations, "
            f"{state['seconds']:.0f} s" + (", halted" if result.halted else ""))
        if (result.halted or state["variations"] >= max_variations
                or state["seconds"] >= max_hours * 3600):
            break
    history = np.asarray(result.history, dtype=np.float64)
    archive = result.archive
    logl = [archive.elites[k].logL for k in archive.keys]
    alignment = ctx.alignment
    m = _CLASS_NAME.match(name)
    return {
        "schema": 2, "class": name, "data": m[1], "taxa": int(m[2]), "sites": int(m[3]),
        "patterns": int(alignment.patterns.shape[1]), "seed": seed, "tau": tau,
        "engine": engine, "device": _device_name(engine), "commit": _git_commit(),
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "walkers": settings["walkers"], "checkpoint_every": every,
        "halted": state["halted"],
        "variations_to_halt": state["halt_iter"] if state["halted"] else None,
        "variations": state["variations"], "survey_seconds": state["seconds"],
        "stopped_by": ("halt" if state["halted"] else "max_variations"
                       if state["variations"] >= max_variations else "max_hours"),
        "max_variations": max_variations, "max_hours": max_hours,
        "segments": state["segments"], "niches": int(archive.n_filled),
        "best_logL": float(max(logl)) if logl else None,
        # Each checkpoint: variations, niches filled, best log-likelihood,
        # and the rows the rate rule reads.
        "history": [[float(x) for x in row] for row in history],
        # The QD-score rows (S, N, m) of hifuku.halt, which match the last
        # rows of the history.  The growth exponent at every checkpoint, and
        # so the halt at any tau, can be read from them afterwards.
        "qd": [[float(x) for x in row] for row in np.asarray(result.qd, np.float64)],
    }


def halting(classes, seeds, engine: str, tau: float, max_variations: int, max_hours: float,
            segment_minutes: float, dry_run: bool = False, folder=CLASSES, *,
            out, work=None) -> int:
    """Run every halting survey that has no result yet, smallest class first,
    each seed of every class before the next seed.  Returns the number of
    surveys finished in this call.

    Each result goes to ``out/<class>/``, and each unfinished survey keeps its
    state in ``work`` (``out/work`` by default).  A survey with a result is
    skipped; one with a work file carries on from it.  So the command can be
    stopped at any time and run again, with the same or other classes and
    seeds, to fill out the data.
    """
    import pickle
    work = work or pathlib.Path(out) / "work"
    finished = 0
    for seed in seeds:
        for name, *_ in problem_classes(folder, classes):
            result_path = halting_result_path(name, tau, seed, out)
            work_path = halting_work_path(name, tau, seed, work)
            label = f"{name} seed {seed}"
            if result_path.exists():
                print(f"{label}: done", file=sys.stderr)
                continue
            if dry_run:
                state = (pickle.loads(work_path.read_bytes()) if work_path.exists() else None)
                print(f"{label}: " + ("to begin" if state is None else
                      f"to carry on from {state['variations']} variations"), file=sys.stderr)
                continue
            print(f"{label}:", file=sys.stderr, flush=True)
            try:
                result = halting_survey(
                    name, engine, seed, tau, max_variations, max_hours, segment_minutes,
                    folder, work, say=lambda text: print(f"  {text}", file=sys.stderr,
                                                         flush=True))
            except ValueError as exc:
                print(f"  not run: {exc}", file=sys.stderr)
                continue
            _write_atomically(result_path, (json.dumps(result, indent=1) + "\n").encode())
            work_path.unlink(missing_ok=True)
            finished += 1
            print(f"  wrote {result_path}", file=sys.stderr)
    return finished


# -- the run ------------------------------------------------------------------

def _select(levels, names) -> list:
    chosen = []
    for (level, name), w in WORKLOADS.items():
        if not levels and not names and not w.default:
            continue
        if levels and level not in levels:
            continue
        if names and name not in names:
            continue
        chosen.append(w)
    return sorted(chosen, key=lambda w: (LEVELS.index(w.level), w.name))


def _describe(present: dict) -> str:
    """One line naming each engine's device, or why the engine is absent."""
    parts = []
    for engine in ENGINES:
        state = present.get(engine)
        if state is not True:
            parts.append(f"{engine} absent ({state})")
        elif engine == "cuda":
            dev = _cuda_device()
            parts.append(f"cuda on {dev['name']} (compute {dev['compute_capability']})")
        elif engine == "wgsl":
            a = _adapter()
            parts.append(f"wgsl on {a['device']} ({a['backend']}, {a['type']})")
        else:
            from hifuku.system import cpu_model
            parts.append(f"cpu on {cpu_model()}")
    return "; ".join(parts)


def run(levels, names, engines, size: str, repeats: int, out: pathlib.Path) -> int:
    """Run the chosen workloads and append their records to ``out``."""
    import warnings
    # Numba warns of a small grid, which a small workload uses on purpose.
    try:
        from numba.core.errors import NumbaPerformanceWarning
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
    except ImportError:
        pass
    # The Vulkan loader asks every installed driver to open a device, and a
    # driver for hardware that is not there (a Mesa driver for another GPU, say)
    # can print an error.  Saying so first, and naming what was found after,
    # puts any such message in context.
    print("Looking for GPU engines: CUDA, and WebGPU through every installed "
          "Vulkan, Metal or Direct3D driver.\nA driver for hardware this machine "
          "does not have may print an error here; that is harmless.",
          file=sys.stderr, flush=True)
    present = engines_present()
    print(f"Engines: {_describe(present)}", file=sys.stderr, flush=True)
    base = {"schema": SCHEMA, "run": uuid.uuid4().hex, "machine": machine()}
    count = 0
    with open(out, "a", encoding="utf-8") as stream:
        def write(w, engine, status, body=None, reason=None):
            nonlocal count
            record = {**base, "time": datetime.datetime.now(datetime.timezone.utc)
                      .isoformat(), "level": w.level, "workload": w.name,
                      "engine": engine, "params": {}, "metric": None, "unit": None,
                      "values": [], "warmup": [], "timing": None, "status": status,
                      **(body or {})}
            if reason is not None:
                record["reason"] = reason
            record["params"] = {**record["params"], "size": size}
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            count += 1

        for w in _select(levels, names):
            for engine in w.engines:
                if engines and engine not in engines:
                    continue
                if present.get(engine) is not True:
                    write(w, engine, "skipped", reason=present.get(engine, "unknown"))
                    continue
                print(f"{w.level:>11} {w.name:<20} {engine:<5}", end="", flush=True,
                      file=sys.stderr)
                try:
                    for body in w.run(engine, size, repeats):
                        write(w, engine, "ok", body)
                    print(" ok", file=sys.stderr)
                except Exception as exc:  # noqa: BLE001 - recorded, and the run goes on
                    write(w, engine, "error", reason=f"{type(exc).__name__}: {exc}")
                    print(f" error: {exc}", file=sys.stderr)
                    traceback.print_exc(limit=3, file=sys.stderr)
    return count


#: The ``format`` of a packed run.
PACKED = "hifuku-bench-run"


def pack(records: list) -> dict:
    """One run's records as one JSON document: ``schema``, ``run`` and
    ``machine`` once, then ``measurements``, each a record without them.

    Raises
    ------
    ValueError
        If the records are of more than one run.
    """
    if not records:
        raise ValueError("there are no records to pack")
    first = records[0]
    if any(r["run"] != first["run"] for r in records):
        raise ValueError("the records are of more than one run; pack each run alone")
    shared = ("schema", "run", "machine")
    return {"format": PACKED, "schema": first["schema"], "run": first["run"],
            "machine": first["machine"],
            "measurements": [{k: v for k, v in r.items() if k not in shared} for r in records]}


def unpack(document: dict) -> list:
    """The records of a packed run."""
    if document.get("format") != PACKED:
        raise ValueError(f"not a packed run: its format is {document.get('format')!r}")
    shared = {k: document[k] for k in ("schema", "run", "machine")}
    return [{**shared, **m} for m in document["measurements"]]


def read_records(path) -> list:
    """The records of a run file: a packed run (``.json``) or JSON Lines."""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    if pathlib.Path(path).suffix == ".json":
        return unpack(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def run_files(folder) -> list:
    """The run files in ``folder``, packed and JSON Lines, by name."""
    folder = pathlib.Path(folder)
    return sorted([*folder.glob("*.json"), *folder.glob("*.jsonl")], key=lambda p: p.name)


def load(paths, keep_missing: bool = False):
    """Read runs into one polars table, one row per value.

    The machine and the params are flattened into columns prefixed
    ``machine_`` and ``params_``; of the device profile, only its summary
    and its chosen variant.  Skipped and failed measurements hold no
    value.  They are left out, or with ``keep_missing`` kept as one row each
    with a null value and their ``reason``, so that a table shows which
    engines were absent.
    """
    import polars as pl

    def flat(prefix, value, row):
        if isinstance(value, dict):
            for k, v in value.items():
                flat(f"{prefix}_{k}", v, row)
        else:
            row[prefix] = value

    rows = []
    for path in paths:
        for record in read_records(path):
            if record["status"] != "ok" and not keep_missing:
                continue
            base = {k: record[k] for k in ("schema", "run", "time", "level", "workload",
                                           "engine", "metric", "unit", "timing",
                                           "status")}
            base["reason"] = record.get("reason")
            machine = dict(record["machine"])
            profile = machine.pop("profile", None)
            if isinstance(profile, dict):
                # The summary and the chosen variant only; the whole profile
                # is in the record, and the platforms page reads it there.
                machine["profile"] = {"summary": profile.get("summary"),
                                      "chosen": profile.get("chosen")}
            flat("machine", machine, base)
            flat("params", record["params"], base)
            if record["status"] != "ok":
                rows.append({**base, "repeat": None, "value": None})
            for k, value in enumerate(record["values"]):
                rows.append({**base, "repeat": k, "value": float(value)})
    return pl.DataFrame(rows, infer_schema_length=None)


# -- contributed runs ---------------------------------------------------------

#: The repository whose benchmark issues ``import`` reads.
REPOSITORY = "ryneches/hifuku"
#: Where recorded runs live.
RUNS = _CHECKOUT / "docs" / "benchmarks" / "runs"


def submission_from_text(text: str) -> tuple:
    """``(document, urls)`` from the body of a benchmark issue.

    ``document`` is the packed run pasted into the body, in a code block or
    bare, or None; ``urls`` are links to attached ``.json`` or ``.jsonl``
    files.  The issue form's layout is not relied on: every code block is
    tried, then the text from its first brace to its last.
    """
    import re
    candidates = re.findall(r"```[a-zA-Z]*\n(.*?)```", text, flags=re.S)
    if "{" in text:
        candidates.append(text[text.index("{"):text.rindex("}") + 1])
    for candidate in candidates:
        try:
            document = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(document, dict) and document.get("format") == PACKED:
            return document, []
    urls = re.findall(r"https://github\.com/[^\s)\]]+?\.jsonl?\b", text)
    return None, list(dict.fromkeys(urls))


def _issue_body(number: int, repository: str) -> str:
    """The body of an issue, through the GitHub CLI."""
    result = subprocess.run(["gh", "issue", "view", str(number), "--repo", repository,
                             "--json", "body", "--jq", ".body"],
                            capture_output=True, text=True, check=True)
    return result.stdout


def _download(url: str) -> str:
    import urllib.request
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def run_file_name(records: list) -> str:
    """``bench-<host or runtime>-<UTC time of the first record>.json``."""
    first = records[0]
    machine = first["machine"]
    who = machine.get("host") or machine.get("runtime") or "run"
    when = datetime.datetime.fromisoformat(first["time"].replace("Z", "+00:00"))
    return f"bench-{who}-{when.astimezone(datetime.timezone.utc):%Y%m%dT%H%M%SZ}.json"


def import_issue(number: int, repository: str = REPOSITORY, folder=RUNS,
                 body: Callable = _issue_body, download: Callable = _download) -> pathlib.Path:
    """Write the run of a benchmark issue into ``folder``, packed.

    The run is pasted into the issue, or attached as a ``.json`` or
    ``.jsonl`` file.  Returns the path written.

    Raises
    ------
    ValueError
        If the issue holds no run, or holds a file that is not one.
    FileExistsError
        If ``folder`` already holds a run of that name.
    """
    document, urls = submission_from_text(body(number, repository))
    if document is not None:
        records = unpack(document)
    elif urls:
        text = download(urls[0])
        try:
            records = unpack(json.loads(text))
        except ValueError:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raise ValueError(f"issue {number} holds no benchmark run: paste one, or attach its file")
    path = pathlib.Path(folder) / run_file_name(records)
    if path.exists():
        raise FileExistsError(f"{path} exists")
    path.write_text(json.dumps(pack(records), indent=1) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    from hifuku.constants import HALT_QD_TAU
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("run", help="run workloads and write their records")
    pr.add_argument("--level", nargs="+", choices=LEVELS)
    pr.add_argument("--workload", nargs="+")
    pr.add_argument("--engine", nargs="+", choices=ENGINES)
    pr.add_argument("--size", default="small", choices=SIZES)
    pr.add_argument("--repeats", type=int, default=5)
    pr.add_argument("--out", type=pathlib.Path)
    pr.add_argument("--classes", nargs="+", default=(),
                    help="run only the problem classes whose names start with these "
                         "(dna, protein-64taxa, ...)")
    pr.add_argument("--horizon", type=int, default=ClassSettings.horizon,
                    help="variations each class runs to (default %(default)s)")
    pr.add_argument("--class-cap", type=float, default=ClassSettings.class_cap,
                    help="seconds each class may run on a GPU engine (default %(default)s)")
    pr.add_argument("--cpu-class-cap", type=float, default=ClassSettings.cpu_class_cap,
                    help="seconds each class may run on the CPU engine (default %(default)s)")
    pr.add_argument("--cpu-run-cap", type=float, default=ClassSettings.cpu_run_cap,
                    help="seconds the CPU engine's classes may run in all "
                         "(default %(default)s)")
    pl_ = sub.add_parser("load", help="read runs into one table")
    pl_.add_argument("paths", nargs="+", type=pathlib.Path,
                     help="run files, packed (.json) or JSON Lines (.jsonl)")
    pl_.add_argument("--to", type=pathlib.Path,
                     help="write the table as Parquet, CSV or JSON Lines")
    pl_.add_argument("--keep-missing", action="store_true",
                     help="keep skipped and failed measurements, with a null value")
    pk = sub.add_parser("pack", help="pack a JSON Lines run into one JSON document")
    pk.add_argument("path", type=pathlib.Path)
    pk.add_argument("--out", type=pathlib.Path,
                    help="the packed file (default: the same name, ending .json)")
    pi = sub.add_parser("import", help="write the run of a benchmark issue into the runs")
    pi.add_argument("issue", type=int)
    pi.add_argument("--repo", default=REPOSITORY)
    pi.add_argument("--runs", type=pathlib.Path, default=RUNS)
    ph = sub.add_parser(
        "halting", help="survey the problem classes until they halt (run once, on a "
                        "capable machine); stop it at any time and run it again to go on")
    ph.add_argument("--classes", nargs="+", default=(),
                    help="only the classes whose names start with these")
    ph.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ph.add_argument("--engine", choices=ENGINES,
                    help="default: the first present of cuda, wgsl and cpu")
    ph.add_argument("--tau", type=float, default=HALT_QD_TAU,
                    help="the QD-score halt's tau (default %(default)s, the survey "
                         "default)")
    ph.add_argument("--max-variations", type=int, default=24_000_000,
                    help="a survey that has not halted by then stops (default %(default)s)")
    ph.add_argument("--max-hours", type=float, default=4.0,
                    help="hours of survey time after which a survey stops (default "
                         "%(default)s)")
    ph.add_argument("--segment-minutes", type=float, default=5.0,
                    help="minutes between the saves of a survey's state (default "
                         "%(default)s)")
    ph.add_argument("--out", type=pathlib.Path, required=True,
                    help="the folder for the results, one folder per class "
                         "(the halting study's run folder)")
    ph.add_argument("--work", type=pathlib.Path,
                    help="where unfinished surveys keep their state (default: "
                         "work/ in the --out folder)")
    ph.add_argument("--dry-run", action="store_true",
                    help="say what each survey would do, and run nothing")
    pp = sub.add_parser("profile", help="print the WebGPU device's profile")
    pp.add_argument("--json", action="store_true", help="print the whole profile as JSON")
    args = parser.parse_args(argv)

    if args.command == "halting":
        outside = _package_outside_checkout()
        if outside is not None:
            parser.exit(1, f"bench.py: {outside}\n")
        engine = args.engine
        if engine is None and not args.dry_run:
            present = engines_present()
            engine = next((e for e in ("cuda", "wgsl", "cpu") if present.get(e) is True))
        print(f"halting surveys at tau {args.tau:g}"
              + (f" on {engine}" if engine else " (a dry run; no engine chosen)"),
              file=sys.stderr)
        try:
            n = halting(args.classes, args.seeds, engine, args.tau, args.max_variations,
                        args.max_hours, args.segment_minutes, args.dry_run,
                        out=args.out, work=args.work)
        except KeyboardInterrupt:
            parser.exit(130, "\nstopped; run the same command again to carry on\n")
        print(f"finished {n} surveys", file=sys.stderr)
        return
    if args.command == "pack":
        out = args.out or args.path.with_suffix(".json")
        out.write_text(json.dumps(pack(read_records(args.path)), indent=1) + "\n",
                       encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)
        return
    if args.command == "import":
        path = import_issue(args.issue, args.repo, args.runs)
        print(f"wrote {path}; run python scripts/bench_report.py to add it to the pages",
              file=sys.stderr)
        return
    if args.command == "profile":
        profile = _profile()
        if profile is None:
            parser.exit(1, "bench.py: no WebGPU device, or wgpu is not installed\n")
        if args.json or "error" in profile:
            print(json.dumps(profile, indent=1))
        else:
            from hifuku.wgsl.profile import report_lines
            print("\n".join(report_lines(profile)))
        return
    if args.command == "run":
        global CLASS_SETTINGS
        CLASS_SETTINGS = ClassSettings(
            horizon=args.horizon, class_cap=args.class_cap,
            cpu_class_cap=args.cpu_class_cap, cpu_run_cap=args.cpu_run_cap,
            classes=tuple(args.classes))
        known = sorted({name for _level, name in WORKLOADS})
        unknown = sorted(set(args.workload or ()) - set(known))
        if unknown:
            parser.error(f"unknown workload {', '.join(unknown)}; the workloads are "
                         f"{', '.join(known)}")
        outside = _package_outside_checkout()
        if outside is not None:
            parser.exit(1, f"bench.py: {outside}\n")
        out = args.out or pathlib.Path(
            f"bench-{socket.gethostname()}-"
            f"{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}.json")
        if out.suffix == ".jsonl":
            n = run(args.level, args.workload, args.engine, args.size, args.repeats, out)
            print(f"wrote {n} records to {out}", file=sys.stderr)
            return
        if out.exists():
            parser.exit(1, f"bench.py: {out} exists\n")
        # The records go to a JSON Lines file as they are measured, and are
        # packed when the run ends; a run that stops early leaves that file.
        working = out.with_suffix(".jsonl")
        n = run(args.level, args.workload, args.engine, args.size, args.repeats, working)
        out.write_text(json.dumps(pack(read_records(working)), indent=1) + "\n",
                       encoding="utf-8")
        working.unlink()
        print(f"wrote {n} records to {out}", file=sys.stderr)
        return
    table = load(args.paths, keep_missing=args.keep_missing)
    if args.to is None:
        print(table)
    elif args.to.suffix == ".parquet":
        table.write_parquet(args.to)
    elif args.to.suffix == ".csv":
        table.write_csv(args.to)
    else:
        table.write_ndjson(args.to)


if __name__ == "__main__":
    main()
