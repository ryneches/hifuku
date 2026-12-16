"""The clock a run carries while it works.

Three clocks run at once and are read against each other. A span whose processor
time matches its elapsed time held a processor throughout, so the host limits it.
A span whose processor time falls well below its elapsed time waited.

The tests give the clock a pair of fake clocks that move only when a test
advances them, so every value a span records is exact and none depends on
how fast the machine is or how busy it is.
"""
from __future__ import annotations

import time

import pytest

from hifuku.timing import RunClock

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False


class FakeTimes:
    """An elapsed-time clock and a processor-time clock that a test moves.

    ``work`` advances both by the same amount, as a block that holds a
    processor throughout; ``wait`` advances the elapsed time alone, as a block
    that sleeps or waits on a device.
    """

    def __init__(self):
        self.wall = 0.0
        self.cpu = 0.0

    def work(self, seconds: float) -> None:
        self.wall += seconds
        self.cpu += seconds

    def wait(self, seconds: float) -> None:
        self.wall += seconds

    def clock(self, **kwargs) -> RunClock:
        """A RunClock that reads these two clocks."""
        return RunClock(wall_clock=lambda: self.wall, cpu_clock=lambda: self.cpu, **kwargs)


@pytest.fixture
def times():
    return FakeTimes()


def test_the_default_clocks_are_the_system_ones():
    clock = RunClock()
    assert clock.wall_clock is time.perf_counter
    assert clock.cpu_clock is time.process_time


class TestOneSpan:

    def test_a_span_records_elapsed_and_processor_time(self, times):
        clock = times.clock()
        with clock.span("work"):
            times.work(0.02)
        assert clock.wall("work") == 0.02
        assert clock.cpu("work") == 0.02

    def test_waiting_shows_as_elapsed_time_without_processor_time(self, times):
        clock = times.clock()
        with clock.span("wait"):
            times.wait(0.05)
        assert clock.wall("wait") == 0.05
        assert clock.cpu("wait") == 0.0

    def test_a_span_hands_back_its_own_record(self, times):
        clock = times.clock()
        with clock.span("work") as record:
            times.work(0.02)
        assert record.wall == clock.wall("work") == 0.02

    def test_a_name_that_never_ran_reads_zero(self):
        assert RunClock().wall("absent") == 0.0


class TestASpanUsedRepeatedly:

    def test_the_times_accumulate(self, times):
        clock = times.clock()
        for _ in range(3):
            with clock.span("gene"):
                times.work(0.5)
        assert clock.wall("gene") == 1.5

    def test_the_run_count_follows(self, times):
        clock = times.clock()
        for _ in range(3):
            with clock.span("gene"):
                times.work(0.5)
        assert clock.spans["gene"].count == 3


class TestNesting:

    def test_an_outer_span_holds_the_inner_one(self, times):
        clock = times.clock()
        with clock.span("outer"):
            with clock.span("inner"):
                times.work(0.5)
            times.work(0.25)
        assert clock.wall("inner") == 0.5
        assert clock.wall("outer") == 0.75

    def test_an_exception_still_closes_the_span(self, times):
        clock = times.clock()
        with pytest.raises(RuntimeError):
            with clock.span("work"):
                times.work(0.5)
                raise RuntimeError("stop")
        assert clock.wall("work") == 0.5


class TestTotals:

    def test_a_prefix_sums_its_siblings(self, times):
        clock = times.clock()
        with clock.span("survey/0/a"):
            times.work(0.5)
        with clock.span("survey/0/b"):
            times.work(0.25)
        with clock.span("prepare"):
            times.work(2.0)
        total = clock.total("survey/")
        assert total.count == 2
        assert total.wall == 0.75

    def test_an_empty_prefix_sums_everything(self, times):
        clock = times.clock()
        with clock.span("a"):
            times.work(0.5)
        with clock.span("b"):
            times.work(0.5)
        assert clock.total().count == 2


class TestTheDeviceClock:

    def test_a_host_run_spends_no_device_time(self, times):
        clock = times.clock(device="cpu")
        with clock.span("work"):
            times.work(0.5)
        assert clock.spans["work"].device == 0.0

    def test_a_host_run_picks_the_timer_that_measures_nothing(self):
        from hifuku.timing import HostWork, work_timer_for
        assert isinstance(work_timer_for("cpu"), HostWork)

    def test_a_device_run_picks_the_timer_that_uses_events(self):
        from hifuku.timing import CudaWork, work_timer_for
        assert isinstance(work_timer_for("cuda"), CudaWork)

    def test_a_wgsl_run_needs_no_cuda_timer(self):
        """CUDA events need CUDA, which a WebGPU device need not have."""
        from hifuku.timing import HostWork, work_timer_for
        assert isinstance(work_timer_for("wgsl"), HostWork)

    def test_host_work_alone_reports_no_device_time(self, times):
        """The clock reads the engine's timer, and an idle engine adds nothing.

        A device clock that timed the span itself would report the whole span
        here, because a CUDA event takes its timestamp when the device reaches
        it and would measure the device sitting idle.
        """
        clock = times.clock(device="cuda")
        with clock.span("host only"):
            times.work(0.2)
        span = clock.spans["host only"]
        assert span.wall == 0.2
        assert span.device == 0.0

    @pytest.mark.skipif(not _CUDA, reason="CUDA required")
    def test_device_work_is_counted_when_the_engine_wraps_it(self):
        # This one runs real device work, because the device timer is what it
        # tests; it asserts only that the device time is positive and within
        # the elapsed time, which no machine's speed can break.
        import numpy as np
        from numba import cuda
        from hifuku.timing import CudaWork

        @cuda.jit
        def spin(out, rounds):
            i = cuda.grid(1)
            if i < out.size:
                acc = 0.0
                for _ in range(rounds):
                    acc += 1.0
                out[i] = acc

        out = cuda.to_device(np.zeros(1 << 16, dtype=np.float64))
        timer = CudaWork()
        spin[256, 256](out, 1)          # compile before measuring
        cuda.synchronize()
        clock = RunClock(device="cuda", device_work=timer)
        with clock.span("device work"):
            with timer:
                spin[256, 256](out, 200000)
            cuda.synchronize()
        span = clock.spans["device work"]
        assert span.device > 0.0
        assert span.device <= span.wall + 1e-3


class TestWhatGoesBesideTheResult:

    def test_every_span_flattens_to_scalars(self, times):
        clock = times.clock()
        with clock.span("trees"):
            times.work(0.5)
        attrs = clock.as_attrs()
        assert attrs["timing/trees/wall"] == 0.5
        assert attrs["timing/trees/count"] == 1
        assert set(attrs) == {"timing/trees/wall", "timing/trees/cpu",
                              "timing/trees/device", "timing/trees/count"}

    def test_the_report_names_every_step(self, times):
        clock = times.clock()
        with clock.span("trees"):
            times.work(0.5)
        with clock.span("charts"):
            times.work(0.5)
        text = clock.report()
        assert "trees" in text and "charts" in text

    def test_a_clock_that_ran_nothing_says_so(self):
        assert "no spans" in RunClock().report()
