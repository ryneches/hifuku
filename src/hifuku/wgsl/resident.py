"""Storage buffers that stay on a WebGPU device between kernels.

:func:`~hifuku.wgsl.device.run_kernel` uploads its inputs and reads its output
on every call, which suits a test of one kernel.  A survey instead keeps its
walkers, its elite pool and its counters on the device for the whole run, and
moves to the host only what a reader asks for.  :class:`Resident` holds such
buffers by name, runs a sequence of kernels on them in one submission, and
reads back a slice of one buffer.

WebGPU makes the writes of one dispatch visible to the dispatches that come
after it in the same submission, so a sequence needs no barrier of its own.

This module needs the extra ``hifuku[wgsl]``, as :mod:`hifuku.wgsl.device`
does.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from hifuku.wgsl.arithmetic import Arithmetic
from hifuku.wgsl.device import (
    KernelRecord,
    _wgpu,
    compute_pipeline,
    default_device,
    record,
    runtime_group,
    workgroup_limit,
)
from hifuku.constants import WGSL_RUNTIME_GROUP, WGSL_WORKGROUP_SIZE

# Fills a buffer with one 32-bit word, so that a buffer is filled without a
# host array of its size.
_FILL = f"""
@group(0) @binding(0) var<storage, read_write> words: array<u32>;
@group(0) @binding(1) var<storage, read> value: array<u32>;
@compute @workgroup_size({WGSL_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {{
    let i = id.x + id.y * groups.x * {WGSL_WORKGROUP_SIZE}u;
    if (i < arrayLength(&words)) {{ words[i] = value[0]; }}
}}
"""


@dataclass(frozen=True)
class Step:
    """One dispatch of a sequence.

    ``bindings`` gives group 0 in binding order.  An entry is the name of a
    resident buffer, or a host array that goes to the device for this
    submission only.  ``workgroups`` is a count, or an ``(x, y)`` pair for a
    count above the per-dimension limit.
    """

    code: str
    workgroups: int | tuple
    bindings: Sequence
    name: str = "kernel"
    arithmetic: Arithmetic | None = None


@dataclass
class _Buffer:
    buffer: object
    dtype: np.dtype
    size: int            # elements


def _words(nbytes: int) -> int:
    """Bytes rounded up to a whole number of 32-bit words, at least one."""
    return max(4, (nbytes + 3) // 4 * 4)


#: The logs that :func:`recording` has open.
_LOGS: list = []


@contextmanager
def recording():
    """Log every allocation, write and run of every :class:`Resident` in the
    ``with`` block, in 32-bit words, and yield the log.

    An entry is ``("alloc", name, n_words)``, ``("write", name, word_offset,
    words)`` or ``("run", steps)``.  Each step is ``(code, workgroups,
    bindings, needs_runtime, name)``, and a binding is a buffer name or the
    host words that the step binds for its submission.  The browser export
    replays such a log to set up a survey on another WebGPU device.
    """
    log: list = []
    _LOGS.append(log)
    try:
        yield log
    finally:
        _LOGS.remove(log)


def _log(entry) -> None:
    for log in _LOGS:
        log.append(entry)


class Resident:
    """Named storage buffers on the process's WebGPU device.

    An element type must be a whole number of 32-bit words: a 64-bit element
    is two words, low word first, which is how a WGSL kernel reads it.
    """

    def __init__(self):
        self.device = default_device()
        self._buffers: dict[str, _Buffer] = {}

    def _get(self, name: str) -> _Buffer:
        try:
            return self._buffers[name]
        except KeyError:
            raise KeyError(f"no resident buffer is named {name!r}") from None

    def alloc(self, name: str, dtype, shape, fill=None) -> None:
        """Create the buffer ``name`` of ``shape`` elements of ``dtype``.

        The buffer holds zeros, or ``fill`` in every element when it is given.
        A fill of a 32-bit type runs on the device.  A fill of a 64-bit type
        is uploaded, since a survey keeps only small 64-bit buffers.
        """
        wgpu = _wgpu()
        dtype = np.dtype(dtype)
        if dtype.itemsize % 4:
            raise ValueError(f"{dtype} is not a whole number of 32-bit words")
        size = int(np.prod(shape, dtype=np.int64))
        usage = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
                 | wgpu.BufferUsage.COPY_DST)
        buffer = self.device.create_buffer(size=_words(size * dtype.itemsize),
                                           usage=usage)
        self._buffers[name] = _Buffer(buffer, dtype, size)
        _log(("alloc", name, size * dtype.itemsize // 4))
        if fill is None or size == 0:
            return
        value = np.array([fill], dtype=dtype)
        if dtype.itemsize == 4:
            groups = -(-size // WGSL_WORKGROUP_SIZE)
            self.run([Step(_FILL, self.grid(groups),
                           (name, value.view(np.uint32)), name="fill")])
        else:
            self.write(name, np.full(size, fill, dtype=dtype))

    def release(self) -> None:
        """Destroy every buffer, so that the device can give its memory back
        at once rather than when Python collects the objects."""
        for b in self._buffers.values():
            b.buffer.destroy()
        self._buffers.clear()

    def grid(self, groups: int, limit: int | None = None):
        """A workgroup count as ``(x, y)`` within the per-dimension limit.

        A kernel that takes ``(x, y)`` numbers its invocations
        ``id.x + id.y * x * WGSL_WORKGROUP_SIZE``.  ``limit`` defaults to the
        device's limit.
        """
        if limit is None:
            limit = workgroup_limit()
        if groups <= limit:
            return groups
        return (limit, -(-groups // limit))

    def write(self, name: str, array, offset: int = 0) -> None:
        """Copy ``array`` into ``name`` from element ``offset``."""
        b = self._get(name)
        data = np.ascontiguousarray(array, dtype=b.dtype).reshape(-1)
        if offset < 0 or offset + data.size > b.size:
            raise ValueError(f"a write of {data.size} elements at {offset} runs "
                             f"past the end of {name!r}, which holds {b.size}")
        if data.size:
            _log(("write", name, offset * b.dtype.itemsize // 4,
                  data.view(np.uint32).copy()))
            self.device.queue.write_buffer(b.buffer, offset * b.dtype.itemsize,
                                           data)

    def read(self, name: str, lo: int, hi: int) -> np.ndarray:
        """Copy elements ``[lo, hi)`` of ``name`` to the host.

        Only that range moves.  The call waits for every submission before it.
        """
        b = self._get(name)
        if not 0 <= lo <= hi <= b.size:
            raise ValueError(f"a read of [{lo}, {hi}) runs past the end of "
                             f"{name!r}, which holds {b.size}")
        if hi == lo:
            return np.empty(0, dtype=b.dtype)
        item = b.dtype.itemsize
        data = self.device.queue.read_buffer(b.buffer, lo * item, (hi - lo) * item)
        return np.frombuffer(bytes(data), dtype=b.dtype).copy()

    def run(self, steps: Sequence[Step]) -> None:
        """Encode ``steps`` in order in one submission, and wait for it."""
        wgpu = _wgpu()
        start = time.perf_counter()
        compiled = False
        prepared = []
        for step in steps:
            pipeline, fresh = compute_pipeline(self.device, step.code)
            compiled = compiled or fresh
            prepared.append((step, pipeline))
        compiled_at = time.perf_counter()
        if _LOGS:
            _log(("run", [
                (step.code, step.workgroups,
                 tuple(entry if isinstance(entry, str)
                       else np.ascontiguousarray(entry).view(np.uint32).copy()
                       for entry in step.bindings),
                 bool(step.arithmetic is not None and step.arithmetic.needs_runtime),
                 step.name)
                for step in steps]))

        encoder = self.device.create_command_encoder()
        compute_pass = encoder.begin_compute_pass()
        for step, pipeline in prepared:
            members = []
            for entry in step.bindings:
                if isinstance(entry, str):
                    members.append(self._get(entry).buffer)
                else:
                    members.append(self.device.create_buffer_with_data(
                        data=np.ascontiguousarray(entry),
                        usage=wgpu.BufferUsage.STORAGE))
            group = self.device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0),
                entries=[{"binding": i,
                          "resource": {"buffer": m, "offset": 0, "size": m.size}}
                         for i, m in enumerate(members)])
            compute_pass.set_pipeline(pipeline)
            compute_pass.set_bind_group(0, group)
            if step.arithmetic is not None and step.arithmetic.needs_runtime:
                compute_pass.set_bind_group(
                    WGSL_RUNTIME_GROUP, runtime_group(self.device, pipeline))
            grid = step.workgroups
            if isinstance(grid, tuple):
                compute_pass.dispatch_workgroups(*grid)
            else:
                compute_pass.dispatch_workgroups(grid)
        compute_pass.end()
        uploaded_at = time.perf_counter()
        self.device.queue.submit([encoder.finish()])
        self.device.queue.on_submitted_work_done_sync()
        record(KernelRecord("+".join(s.name for s in steps), compiled,
                            compiled_at - start, uploaded_at - compiled_at,
                            time.perf_counter() - uploaded_at))
