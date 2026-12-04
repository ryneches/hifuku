"""Benchmark the hifuku engines on this machine, in one record format.

Each run times the workloads of the CPU, CUDA and WGSL engines that are
present on the machine, and writes one JSON object per measurement to a JSON
Lines file.  Runs from many machines concatenate into one table, with
``load``, for plotting and analysis.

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
    python scripts/bench.py run                       # every workload, size small
    python scripts/bench.py run --size medium --level kernel
    python scripts/bench.py run --workload walk_pass --engine wgsl cuda
    python scripts/bench.py load runs/*.jsonl --to table.parquet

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
synchronize; ``wall`` is host time of host work.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import pathlib
import platform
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

def _cpu_model() -> str:
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith(("model name", "Model", "Hardware")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def _memory_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=5, cwd=pathlib.Path(__file__).parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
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
    """What this machine is, for every record of the run."""
    import numba
    try:
        from hifuku._version import __version__ as hifuku_version
    except Exception:  # noqa: BLE001 - an uninstalled tree
        hifuku_version = None
    return {"host": socket.gethostname(), "os": platform.platform(),
            "cpu": _cpu_model(), "cpus": os.cpu_count(), "memory_bytes": _memory_bytes(),
            "python": platform.python_version(), "numpy": np.__version__,
            "numba": numba.__version__, "hifuku": hifuku_version,
            "commit": _git_commit(), "adapter": _adapter(), "cuda": _cuda_device()}


def engines_present() -> dict:
    """Each engine, mapped to True or to the reason it cannot run here."""
    present = {"cpu": True}
    present["cuda"] = True if _cuda_device() else "no CUDA device"
    if _adapter() is None:
        present["wgsl"] = "no WebGPU device, or wgpu is not installed"
    else:
        # The first WGSL call chooses the float-float arithmetic by running
        # probe kernels.  Choosing it here keeps them out of every timing.
        from hifuku.wgsl.likelihood import choose_arithmetic
        choose_arithmetic()
        present["wgsl"] = True
    return present


# -- timing -------------------------------------------------------------------

def time_wgsl(call: Callable, repeats: int, names: Iterable[str] | None = None,
              warmup: int = 1) -> tuple[list, list]:
    """``(warmup, values)``: seconds of the WGSL work in each call.

    Each value sums the host-timed records of the kernels named ``names``
    (every kernel when None), from the submission to the end of the device
    work.  Compilation is not in a record's run time.
    """
    from hifuku.wgsl.device import profiling
    names = None if names is None else set(names)
    out = []
    for _ in range(warmup + repeats):
        with profiling() as records:
            call()
        out.append(sum(r.run_s for r in records if names is None or r.name in names))
    return out[:warmup], out[warmup:]


def time_cuda(call: Callable, repeats: int, warmup: int = 1) -> tuple[list, list]:
    """``(warmup, values)``: seconds from a launch to its synchronize."""
    from numba import cuda
    out = []
    for _ in range(warmup + repeats):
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
    """One workload: ``run(engine, size, repeats)`` yields measured records."""

    level: str
    name: str
    engines: tuple
    run: Callable


WORKLOADS: dict = {}


def workload(level: str, name: str, engines: tuple):
    def register(fn):
        WORKLOADS[(level, name)] = Workload(level, name, engines, fn)
        return fn
    return register


# -- calibration --------------------------------------------------------------

#: Words copied by the bandwidth workload, invocations of the fma workload.
_CALIBRATION = {"smoke": (1 << 18, 1 << 12), "small": (1 << 24, 1 << 16),
                "medium": (1 << 26, 1 << 18), "large": (1 << 28, 1 << 20)}
#: Iterations of the fma loop; each does four independent fma chains.
_FMA_LOOP = 1024


def _wgsl_kernels():
    from hifuku.constants import WGSL_WORKGROUP_SIZE as G
    index = f"let i = id.x + id.y * groups.x * {G}u;"
    head = (f"@compute @workgroup_size({G})\nfn main(@builtin(global_invocation_id) id: "
            f"vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {{\n    {index}\n")
    copy = ("@group(0) @binding(0) var<storage, read> source: array<u32>;\n"
            "@group(0) @binding(1) var<storage, read_write> sink: array<u32>;\n"
            + head + "    if (i < arrayLength(&sink)) { sink[i] = source[i]; }\n}\n")
    fma_loop = ("@group(0) @binding(0) var<storage, read_write> sink: array<f32>;\n"
                + head
                + "    if (i >= arrayLength(&sink)) { return; }\n"
                "    var a = f32(i) * 1e-9; var b = a + 1e-9; var c = b + 1e-9; "
                "var d = c + 1e-9;\n"
                f"    for (var k = 0u; k < {_FMA_LOOP}u; k = k + 1u) {{\n"
                "        a = fma(a, 0.999, 1e-7); b = fma(b, 0.999, 1e-7);\n"
                "        c = fma(c, 0.999, 1e-7); d = fma(d, 0.999, 1e-7);\n"
                "    }\n    sink[i] = a + b + c + d;\n}\n")
    empty = ("@group(0) @binding(0) var<storage, read_write> sink: array<u32>;\n"
             + head + "    if (i == 0u) { sink[0] = sink[0] + 1u; }\n}\n")
    return copy, fma_loop, empty


@workload("calibration", "copy_bandwidth", ("wgsl", "cuda"))
def _copy_bandwidth(engine, size, repeats):
    words = _CALIBRATION[size][0]
    params = {"bytes_moved": 8 * words}
    if engine == "wgsl":
        from hifuku.wgsl.resident import Resident, Step
        from hifuku.constants import WGSL_WORKGROUP_SIZE as G
        r = Resident()
        r.alloc("source", np.uint32, (words,), fill=1)
        r.alloc("sink", np.uint32, (words,))
        step = Step(_wgsl_kernels()[0], r.grid(-(-words // G)), ("source", "sink"),
                    name="copy")
        record = measured(params, *time_wgsl(lambda: r.run([step]), repeats), "host")
        r.release()
    else:
        from numba import cuda
        source = cuda.device_array(words, np.uint32)
        sink = cuda.device_array(words, np.uint32)
        record = measured(params, *time_cuda(lambda: sink.copy_to_device(source),
                                             repeats), "device")
    yield record
    yield rate(record, "bandwidth", "GB/s", 8 * words / 1e9)


@workload("calibration", "fma_throughput", ("wgsl", "cuda"))
def _fma_throughput(engine, size, repeats):
    n = _CALIBRATION[size][1]
    flops = 2 * 4 * _FMA_LOOP * n
    params = {"invocations": n, "loop": _FMA_LOOP, "flops": flops}
    if engine == "wgsl":
        from hifuku.wgsl.resident import Resident, Step
        from hifuku.constants import WGSL_WORKGROUP_SIZE as G
        r = Resident()
        r.alloc("sink", np.float32, (n,))
        step = Step(_wgsl_kernels()[1], r.grid(-(-n // G)), ("sink",), name="fma")
        record = measured(params, *time_wgsl(lambda: r.run([step]), repeats), "host")
        r.release()
    else:
        from numba import cuda, float32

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

        sink = cuda.device_array(n, np.float32)
        record = measured(params, *time_cuda(lambda: fma_loop[-(-n // 128), 128](sink),
                                             repeats), "device")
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

        @cuda.jit
        def empty(sink):
            if cuda.grid(1) == 0:
                sink[0] += 1

        sink = cuda.device_array(1, np.uint32)
        record = measured({}, *time_cuda(lambda: empty[1, 32](sink), repeats), "device")
    yield record


# -- the run ------------------------------------------------------------------

def _select(levels, names) -> list:
    chosen = []
    for (level, name), w in WORKLOADS.items():
        if levels and level not in levels:
            continue
        if names and name not in names:
            continue
        chosen.append(w)
    return sorted(chosen, key=lambda w: (LEVELS.index(w.level), w.name))


def run(levels, names, engines, size: str, repeats: int, out: pathlib.Path) -> int:
    """Run the chosen workloads and append their records to ``out``."""
    import warnings
    # Numba warns of a small grid, which a small workload uses on purpose.
    try:
        from numba.core.errors import NumbaPerformanceWarning
        warnings.simplefilter("ignore", NumbaPerformanceWarning)
    except ImportError:
        pass
    present = engines_present()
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


def load(paths):
    """Read runs into one polars table, one row per value.

    The machine and the params are flattened into columns prefixed
    ``machine_`` and ``params_``.  Skipped and failed measurements, which hold
    no value, are left out.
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
        for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["status"] != "ok":
                continue
            base = {k: record[k] for k in ("schema", "run", "time", "level", "workload",
                                           "engine", "metric", "unit", "timing")}
            flat("machine", record["machine"], base)
            flat("params", record["params"], base)
            for k, value in enumerate(record["values"]):
                rows.append({**base, "repeat": k, "value": float(value)})
    return pl.DataFrame(rows, infer_schema_length=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("run", help="run workloads and write their records")
    pr.add_argument("--level", nargs="+", choices=LEVELS)
    pr.add_argument("--workload", nargs="+")
    pr.add_argument("--engine", nargs="+", choices=ENGINES)
    pr.add_argument("--size", default="small", choices=SIZES)
    pr.add_argument("--repeats", type=int, default=5)
    pr.add_argument("--out", type=pathlib.Path)
    pl_ = sub.add_parser("load", help="read runs into one table")
    pl_.add_argument("paths", nargs="+", type=pathlib.Path)
    pl_.add_argument("--to", type=pathlib.Path,
                     help="write the table as Parquet, CSV or JSON Lines")
    args = parser.parse_args(argv)

    if args.command == "run":
        out = args.out or pathlib.Path(
            f"bench-{socket.gethostname()}-"
            f"{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}.jsonl")
        n = run(args.level, args.workload, args.engine, args.size, args.repeats, out)
        print(f"wrote {n} records to {out}", file=sys.stderr)
        return
    table = load(args.paths)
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
