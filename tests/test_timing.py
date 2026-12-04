"""The clock a run carries while it works.

Three clocks run at once and are read against each other. A span whose processor
time matches its elapsed time held a processor throughout, so the host limits it.
A span whose processor time falls well below its elapsed time waited.
"""
from __future__ import annotations

import time

import pytest

from hifuku.timing import RunClock, Span

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False


def burn(seconds=0.02):
    """Hold a processor for ``seconds`` of this thread's processor time.

    The loop counts this thread's processor time, not elapsed time, so a
    thread that the host or the interpreter lock deschedules still uses the
    time asked.  Processor time never exceeds elapsed time, so the span also
    lasts at least ``seconds`` on the wall clock.
    """
    end = time.thread_time() + seconds
    while time.thread_time() < end:
        pass


def wait_until_quiet(window=0.02, limit=2.0):
    """Wait until no thread of this process holds a processor.

    The cpu clock is process time, which sums every thread of the process.  A
    thread pool that an earlier test used can still spin: OpenBLAS workers
    busy-wait for about 0.1 s after a call, and twenty of them give a second of
    processor time in a 50 ms wait.  This waits for a window in which the
    process uses less than a tenth of one processor, and gives up after
    ``limit`` seconds.
    """
    end = time.perf_counter() + limit
    while time.perf_counter() < end:
        wall, cpu = time.perf_counter(), time.process_time()
        time.sleep(window)
        if time.process_time() - cpu < 0.1 * (time.perf_counter() - wall):
            return


def test_burn_holds_a_processor_for_the_time_asked_while_another_thread_competes():
    # A second busy thread takes the interpreter lock part of the time, as a
    # busy host takes the processor.  burn must still use the processor time
    # asked of it, or the span tests below fail on a busy machine.
    import threading

    stop = threading.Event()

    def compete():
        while not stop.is_set():
            pass

    rival = threading.Thread(target=compete)
    rival.start()
    try:
        start = time.thread_time()
        burn(0.02)
        used = time.thread_time() - start
    finally:
        stop.set()
        rival.join()
    assert used >= 0.02


class TestOneSpan:

    def test_a_span_records_elapsed_time(self):
        clock = RunClock()
        with clock.span("work"):
            burn()
        assert clock.wall("work") >= 0.015

    def test_a_span_records_processor_time(self):
        clock = RunClock()
        with clock.span("work"):
            burn()
        assert clock.cpu("work") >= 0.010

    def test_waiting_shows_as_elapsed_time_without_processor_time(self):
        wait_until_quiet()
        clock = RunClock()
        with clock.span("wait"):
            time.sleep(0.05)
        assert clock.wall("wait") >= 0.04
        assert clock.cpu("wait") < clock.wall("wait") / 2

    def test_a_span_hands_back_its_own_record(self):
        clock = RunClock()
        with clock.span("work") as record:
            burn()
        assert record.wall == clock.wall("work")

    def test_a_name_that_never_ran_reads_zero(self):
        assert RunClock().wall("absent") == 0.0


class TestASpanUsedRepeatedly:

    def test_the_times_accumulate(self):
        clock = RunClock()
        for _ in range(3):
            with clock.span("gene"):
                burn()
        assert clock.wall("gene") >= 0.045

    def test_the_run_count_follows(self):
        clock = RunClock()
        for _ in range(3):
            with clock.span("gene"):
                burn(0.001)
        assert clock.spans["gene"].count == 3


class TestNesting:

    def test_an_outer_span_holds_the_inner_one(self):
        clock = RunClock()
        with clock.span("outer"):
            with clock.span("inner"):
                burn()
            burn()
        assert clock.wall("outer") >= clock.wall("inner")

    def test_an_exception_still_closes_the_span(self):
        clock = RunClock()
        with pytest.raises(RuntimeError):
            with clock.span("work"):
                burn()
                raise RuntimeError("stop")
        assert clock.wall("work") > 0.0


class TestTotals:

    def test_a_prefix_sums_its_siblings(self):
        clock = RunClock()
        with clock.span("survey/0/a"):
            burn()
        with clock.span("survey/0/b"):
            burn()
        with clock.span("prepare"):
            burn()
        total = clock.total("survey/")
        assert total.count == 2
        assert total.wall == pytest.approx(
            clock.wall("survey/0/a") + clock.wall("survey/0/b"))

    def test_an_empty_prefix_sums_everything(self):
        clock = RunClock()
        with clock.span("a"):
            burn(0.001)
        with clock.span("b"):
            burn(0.001)
        assert clock.total().count == 2


class TestTheDeviceClock:

    def test_a_host_run_spends_no_device_time(self):
        clock = RunClock(device="cpu")
        with clock.span("work"):
            burn()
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

    def test_host_work_alone_reports_no_device_time(self):
        """The clock reads the engine's timer, and an idle engine adds nothing.

        A device clock that timed the span itself would report the whole 0.2 s
        here, because a CUDA event takes its timestamp when the device reaches
        it and would measure the device sitting idle.
        """
        clock = RunClock(device="cuda")
        with clock.span("host only"):
            burn(0.20)
        span = clock.spans["host only"]
        assert span.wall >= 0.15
        assert span.device == 0.0

    @pytest.mark.skipif(not _CUDA, reason="CUDA required")
    def test_device_work_is_counted_when_the_engine_wraps_it(self):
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

    def test_every_span_flattens_to_scalars(self):
        clock = RunClock()
        with clock.span("trees"):
            burn(0.001)
        attrs = clock.as_attrs()
        assert attrs["timing/trees/wall"] > 0.0
        assert attrs["timing/trees/count"] == 1
        assert set(attrs) == {"timing/trees/wall", "timing/trees/cpu",
                              "timing/trees/device", "timing/trees/count"}

    def test_the_report_names_every_step(self):
        clock = RunClock()
        with clock.span("trees"):
            burn(0.001)
        with clock.span("charts"):
            burn(0.001)
        text = clock.report()
        assert "trees" in text and "charts" in text

    def test_a_clock_that_ran_nothing_says_so(self):
        assert "no spans" in RunClock().report()
