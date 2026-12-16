"""Named spans of run time, gathered while a survey runs.

Reconstructing what a run cost from file modification times gives one number for
a whole command and says nothing about where the time went. A survey that
carries its own timing answers both, and answers them years later.

The standard library supplies the clocks and the shape of the tool. It does not
supply an accumulator of named spans, which is what a run needs, so this module
holds one. It is small on purpose.

Three clocks run at once, and reading them against each other is the point:

    wall     ``time.perf_counter``, elapsed time
    cpu      ``time.process_time``, user and system time on a processor, summed
             over threads, so it passes the elapsed time when threads overlap
    device   how long the device worked, from the timer the engine wraps around
             its own launches, and zero on a host run

Read the three against each other. Device time well below elapsed time means the
run waits on the host for the rest. Processor time near or above elapsed time
means a processor stayed busy throughout, though that alone settles nothing on a
device run, because a synchronize that spins burns processor time while it waits.
The device clock is what separates the two, which is why it measures the device
rather than the host's wait for it.

Ref: no source. The clocks are ``time.perf_counter`` and ``time.process_time``.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field


class CudaWork:
    """Adds up how long the device itself worked, using CUDA events.

    Wrap this around the device work and nothing else::

        with backend.device_work:
            for pass_ in passes:
                kernel[blocks, threads](...)

    Two events bracket the block on the stream, and the time between them goes
    into :attr:`seconds`. Wrapping tightly is the whole requirement. An event
    takes its timestamp when the device reaches it, so a block that also holds
    host work measures the gap the device spent idle waiting for the next
    launch, and the answer comes back equal to the elapsed time. Measured that
    way, 0.2 s of pure host work reports 0.2 s of device time, which says
    nothing.

    Reading an event needs the work before it to have finished, so the events
    are kept and drained later rather than synchronized here. :attr:`seconds`
    drains the ones that are ready.
    """

    def __init__(self) -> None:
        self._seconds = 0.0
        self._pending = []

    def __enter__(self) -> "CudaWork":
        from numba import cuda
        self._start = cuda.event()
        self._start.record()
        return self

    def __exit__(self, *exc) -> bool:
        from numba import cuda
        end = cuda.event()
        end.record()
        self._pending.append((self._start, end))
        return False

    @property
    def seconds(self) -> float:
        """Device seconds gathered so far, draining the events that are ready."""
        while self._pending:
            start, end = self._pending[0]
            if not end.query():
                break
            self._pending.pop(0)
            self._seconds += start.elapsed_time(end) / 1000.0
        return self._seconds

    def drain(self) -> float:
        """Wait for every outstanding event, then report the total."""
        if self._pending:
            self._pending[-1][1].synchronize()
        return self.seconds


class HostWork:
    """Stands in for :class:`CudaWork` on a host run, and measures nothing."""

    def __init__(self) -> None:
        self._seconds = 0.0

    def __enter__(self) -> "HostWork":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    @property
    def seconds(self) -> float:
        return self._seconds

    def drain(self) -> float:
        return 0.0


def work_timer_for(device: str):
    """The timer that suits *device*: CUDA events on a CUDA device, and
    otherwise a timer that measures nothing, so that a host or WebGPU run
    needs no CUDA."""
    return CudaWork() if device in ("cuda", "gpu") else HostWork()


@dataclass
class Span:
    """What one named piece of work cost.

    A name used more than once accumulates, so a span named for a step that runs
    per gene holds the total over every gene, and ``count`` says how many.
    """

    name: str
    wall: float = 0.0
    cpu: float = 0.0
    device: float = 0.0
    count: int = 0

    def add(self, wall: float, cpu: float, device: float) -> None:
        self.wall += wall
        self.cpu += cpu
        self.device += device
        self.count += 1


@dataclass
class RunClock:
    """Gathers named spans over one run.

    Open a span around each piece of work worth measuring::

        clock = RunClock(device="cuda")
        with clock.span("trees"):
            trees = [nj_tree(a, tt) for a in alignments]

    A span returns its own record, so a caller that needs the numbers of one
    piece of work reads them without going back to the clock::

        with clock.span("survey/0/capsid") as one:
            run_survey(...)
        print(one.wall)

    Spans may nest. Each one measures itself alone, so an outer span holds the
    time of the inner ones as well and the two are not added together.

    Attributes
    ----------
    device : str
        The engine the run uses, which picks the timer each span opens. A
        device run measures the device with CUDA events, so its device time is
        its own number rather than a copy of the elapsed time.
    spans : dict
        Name to :class:`Span`, in the order the names first appeared.
    """

    device: str = "cpu"
    spans: dict = field(default_factory=dict)
    #: The timer the engine wraps around its own device work.  A span reads how
    #: far this has moved while the span was open, so the device time it reports
    #: is the device's own and not the host's wait for it.  A run whose engine
    #: never wraps anything reports zero, which is correct for the host engine.
    device_work: object = field(default_factory=HostWork)
    #: The elapsed-time and processor-time clocks, in seconds.  A test passes
    #: clocks that it advances itself, so what a span records does not depend
    #: on the speed of the machine or on how busy it is.
    wall_clock: object = field(default=time.perf_counter, compare=False, repr=False)
    cpu_clock: object = field(default=time.process_time, compare=False, repr=False)

    @contextlib.contextmanager
    def span(self, name: str):
        """Measure the block, and add what it cost to the span called *name*."""
        record = self.spans.get(name)
        if record is None:
            record = self.spans[name] = Span(name=name)
        device_start = self.device_work.seconds
        wall_start = self.wall_clock()
        cpu_start = self.cpu_clock()
        try:
            yield record
        finally:
            record.add(self.wall_clock() - wall_start,
                       self.cpu_clock() - cpu_start,
                       self.device_work.drain() - device_start)

    def wall(self, name: str) -> float:
        """Elapsed seconds gathered under *name*, or zero if it never ran."""
        record = self.spans.get(name)
        return record.wall if record else 0.0

    def cpu(self, name: str) -> float:
        """Processor seconds gathered under *name*, or zero if it never ran."""
        record = self.spans.get(name)
        return record.cpu if record else 0.0

    def total(self, prefix: str = "") -> Span:
        """Sum every span whose name starts with *prefix*.

        Sibling spans do not overlap, so summing them is meaningful. Summing a
        span together with one nested inside it is not, which is why the caller
        chooses the prefix.
        """
        out = Span(name=prefix or "total")
        for name, record in self.spans.items():
            if name.startswith(prefix):
                out.wall += record.wall
                out.cpu += record.cpu
                out.device += record.device
                out.count += record.count
        return out

    def as_attrs(self, prefix: str = "timing") -> dict:
        """The spans flattened to scalars, ready to store beside a result.

        A key reads ``<prefix>/<span name>/<clock>``, so a reader picks out one
        step and one clock without parsing anything.
        """
        out: dict[str, float] = {}
        for name, record in self.spans.items():
            out[f"{prefix}/{name}/wall"] = float(record.wall)
            out[f"{prefix}/{name}/cpu"] = float(record.cpu)
            out[f"{prefix}/{name}/device"] = float(record.device)
            out[f"{prefix}/{name}/count"] = int(record.count)
        return out

    def report(self) -> str:
        """The spans as a table, longest first, for a person to read."""
        if not self.spans:
            return "no spans recorded"
        width = max(len(n) for n in self.spans)
        lines = [f"{'step':>{width}}  {'wall s':>9} {'cpu s':>9} "
                 f"{'device s':>9} {'runs':>5}"]
        for record in sorted(self.spans.values(), key=lambda s: -s.wall):
            lines.append(f"{record.name:>{width}}  {record.wall:9.2f} "
                         f"{record.cpu:9.2f} {record.device:9.2f} "
                         f"{record.count:5d}")
        return "\n".join(lines)
