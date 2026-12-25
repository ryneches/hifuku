"""Tests for the shared survey driver, the backend protocol, and the monitor.

A fake backend stands in for a device.  It replays a scripted statistics stream
and records every protocol call, so the driver's halt rule, its read accounting,
and its call order are testable without a GPU and without an alignment.
"""
from types import SimpleNamespace

import numpy as np

from hifuku import constants
import pytest

from hifuku.backend import Capabilities, Stats
from hifuku.driver import run_survey
from hifuku.monitor import Checkpoint, bind_monitor
from hifuku.params import ArchiveParams


class _FakeArchive(str):
    """What ``FakeBackend.finalize`` hands back: the literal string callers
    compare against, carrying just enough shape for a resumed run's
    bookkeeping to read.  Every niche shares one log-likelihood, matching
    ``FakeBackend.read_elites``.
    """

    def __new__(cls, n_keys, best):
        self = super().__new__(cls, "archive")
        self.n_filled = n_keys
        self.keys = [(i, 0) for i in range(n_keys)]
        self.elites = {k: SimpleNamespace(logL=best, z=0.0, lam=None) for k in self.keys}
        return self

    def newick_at(self, key):
        return "fake"


class FakeBackend:
    """A backend that replays a scripted ``(n_new, gain)`` stream per checkpoint.

    Every protocol call appends its name to ``calls``.  A monitor under test
    appends ``"monitor"`` to the same list, so call order is one flat sequence.
    """

    def __init__(self, script, *, unified_memory=True, can_read_trees=True,
                 fits_to=1):
        self.script = list(script)
        self.caps = Capabilities(name="fake", unified_memory=unified_memory,
                                 can_read_trees=can_read_trees)
        #: The walker count this fake reports that it holds.
        self.fits_to = fits_to
        self.prepared_with = None
        self.calls = []
        self.submitted = []           # (n_variations, floor) per submit
        self._queue = []
        self._n_keys = 1
        self._gain = 0.0
        self._best = -100.0
        self._pass = 0
        #: A cumulative tally: one proposal per synced pass, and the new niches
        #: of the script as ``new_niche``.
        self._moves = np.zeros((4, len(constants.MOVE_COUNTERS)),
                               dtype=np.int64)

    def fit(self, ctx, params):
        self.calls.append("fit")
        return params.fitted(self.fits_to)

    def prepare(self, ctx, params, *, n_restored=0):
        self.calls.append("prepare")
        self.prepared_with = params
        return {"params": params}

    def seed(self, handle):
        self.calls.append("seed")

    def submit_batch(self, handle, keys, n_variations, floor):
        self.calls.append("submit")
        self.submitted.append((n_variations, float(floor)))
        step = (self.script[self._pass] if self._pass < len(self.script)
                else (0, 0.0))
        self._pass += 1
        self._queue.append(step)

    def sync(self):
        self.calls.append("sync")
        for n_new, gain in self._queue:
            self._n_keys += n_new
            self._gain += gain
            self._best += gain
            self._moves[0, 0] += 1
            self._moves[0, 4] += n_new
        self._queue.clear()

    def read_stats(self, handle):
        self.calls.append("stats")
        return Stats(n_keys=self._n_keys, gain=self._gain, best=self._best,
                     elite_range=10.0, moves=self._moves.copy())

    def read_keys(self, handle, since):
        self.calls.append("keys")
        return np.arange(since, self._n_keys, dtype=np.int64)

    def read_map(self, handle):
        self.calls.append("map")
        return np.full((4, 4), np.nan)

    def read_elites(self, handle):
        self.calls.append("elites")
        n = self._n_keys
        ij = np.stack([np.arange(n), np.zeros(n, int)], axis=1)
        return ij, np.full(n, self._best, dtype=np.float64)

    def read_trees(self, handle):
        self.calls.append("trees")
        return {(0, 0): "tree"}

    def resume(self, handle, archive, rng_state, gain=0.0, moves=None):
        self.calls.append("resume")
        self._pass = rng_state["pass_"]
        self._n_keys = rng_state["n_keys"]
        self._best = rng_state["best"]
        self._gain = gain
        if moves is not None:
            self._moves = np.array(moves, dtype=np.int64)

    def rng_state(self, handle):
        self.calls.append("rng_state")
        return {"engine": "fake", "pass_": self._pass, "n_keys": self._n_keys,
                "gain": self._gain, "best": self._best}

    def finalize(self, handle):
        self.calls.append("finalize")
        return _FakeArchive(self._n_keys, self._best)


#: A cell and an origin given rather than derived.  A real survey leaves both at
#: "auto" and the driver reads them off the chart and the gene, but the backend
#: these tests script measures no tree and carries no chart, so there is nothing
#: for it to read and it has to say.
_STATED_GRID = dict(cell=0.125, origin=0.0)


def _params(**kw):
    base = dict(n_iters=1000, checkpoint_every=100, n_walkers=1, walk_steps=1,
                halt_rule="rate", rate_window=3, rate_coverage_eps=1e-3,
                rate_precision_eps=1e-3, logl_margin=100.0, **_STATED_GRID)
    base.update(kw)
    return ArchiveParams(**base)


def _submits_before_each_monitor(calls):
    """Number of submit calls that precede each monitor call."""
    counts, n = [], 0
    for name in calls:
        if name == "submit":
            n += 1
        elif name == "monitor":
            counts.append(n)
    return counts


# ---- halt rule -------------------------------------------------------------

def test_halt_fires_when_both_windowed_rates_fall_below_threshold():
    """Four productive checkpoints, then quiet ones until the window is clean."""
    script = [(50, 5.0)] * 4 + [(0, 0.0)] * 8
    backend = FakeBackend(script)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert result.halted
    assert result.halt_iter == 7 * 100


def test_no_halt_while_discovery_continues():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert not result.halted
    assert result.halt_iter == -1


def test_force_full_run_ignores_the_halt():
    script = [(50, 5.0)] * 4 + [(0, 0.0)] * 8
    backend = FakeBackend(script)
    result = run_survey(backend, ctx=None, params=_params(force_full_run=True),
                        monitor=False)
    assert not result.halted
    assert result.history[-1][0] == 1000


def test_rates_are_nan_until_the_window_is_full():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(rate_window=5),
                        monitor=False)
    # Row 0 is the seed row; the window needs rate_window checkpoints.
    assert np.isnan(result.history[1:5, 3]).all()
    assert not np.isnan(result.history[5, 3])


def test_history_has_one_row_per_checkpoint_plus_the_seed_row():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert result.history.shape == (11, 5)
    assert result.history[0][0] == 0


def test_rate_window_changes_the_halt_iteration():
    """rate_window must have an effect on every backend."""
    script = [(50, 5.0)] * 4 + [(0, 0.0)] * 12
    short = run_survey(FakeBackend(script), ctx=None,
                       params=_params(rate_window=2), monitor=False)
    long = run_survey(FakeBackend(script), ctx=None,
                      params=_params(rate_window=6), monitor=False)
    assert short.halt_iter < long.halt_iter


# ---- driver bookkeeping ----------------------------------------------------

def test_each_submit_asks_for_one_checkpoint_of_variations():
    backend = FakeBackend([(50, 5.0)] * 20)
    run_survey(backend, ctx=None, params=_params(checkpoint_every=100),
               monitor=False)
    assert {n for n, _ in backend.submitted} == {100}


def test_the_floor_follows_the_best_by_the_margin():
    backend = FakeBackend([(0, 1.0)] * 6)
    run_survey(backend, ctx=None, params=_params(logl_margin=20.0),
               monitor=False)
    # The fake starts at best = -100.0 and gains 1.0 per checkpoint.
    assert backend.submitted[0][1] == pytest.approx(-120.0)
    assert backend.submitted[1][1] == pytest.approx(-119.0)


def test_an_absolute_floor_is_passed_unchanged():
    backend = FakeBackend([(0, 1.0)] * 6)
    run_survey(backend, ctx=None,
               params=_params(logl_margin=None, logl_floor=-5000.0),
               monitor=False)
    assert {floor for _, floor in backend.submitted} == {-5000.0}


def test_finalize_supplies_the_archive():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert result.archive == "archive"
    assert backend.calls[-1] == "finalize"


# ---- landscape --------------------------------------------------------------

def test_the_landscape_has_one_row_per_history_row():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert result.landscape.shape == (result.history.shape[0],
                                      constants.LANDSCAPE_WIDTH)


def test_the_landscape_floor_is_the_gate_floor_of_its_checkpoint():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(logl_margin=10.0),
                        monitor=False)
    best = result.history[1:, 2]
    assert np.allclose(result.landscape[1:, 0], best - 10.0)


def test_the_landscape_floor_with_no_gate_is_the_lowest_elite():
    """With the gate off, the floor falls back to the lowest occupied elite."""
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None,
                        params=_params(logl_margin=None, logl_margin_coeff=None),
                        monitor=False)
    best = result.history[1:, 2]
    assert np.allclose(result.landscape[1:, 0], best)


def test_the_landscape_rows_are_the_rows_of_the_elites_read(monkeypatch):
    """Each row is the row of the elites read at its checkpoint, in order."""
    from hifuku.landscape import landscape_row

    backend = FakeBackend([(50, 5.0)] * 20)
    reads = []
    real_read = backend.read_elites

    def read_elites(handle):
        ij, logl = real_read(handle)
        reads.append((ij.copy(), logl.copy()))
        return ij, logl

    monkeypatch.setattr(backend, "read_elites", read_elites)
    result = run_survey(backend, ctx=None, params=_params(logl_margin=10.0),
                        monitor=False)
    best = result.history[:, 2]
    expected = [landscape_row(ij, logl, b - 10.0)
                for (ij, logl), b in zip(reads, best)]
    assert len(reads) == result.landscape.shape[0]
    assert np.array_equal(result.landscape, np.array(expected), equal_nan=True)


def test_the_landscape_row_is_built_after_the_next_submit(monkeypatch):
    """The elites are read before the next chunk and summarized during it."""
    import hifuku.driver as driver

    backend = FakeBackend([(50, 5.0)] * 20)
    real_row = driver.landscape_row

    def landscape_row(ij, logl, floor):
        backend.calls.append("row")
        return real_row(ij, logl, floor)

    def watch(iters):
        backend.calls.append("monitor")

    monkeypatch.setattr(driver, "landscape_row", landscape_row)
    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    calls = backend.calls
    # Split the calls at each sync.  The first part holds the seed row, and
    # each later part is one checkpoint.
    parts, part = [], []
    for name in calls:
        if name == "sync":
            parts.append(part)
            part = []
        part.append(name)
    parts.append(part)
    checkpoints = parts[2:]
    assert len(checkpoints) == 10
    for k, part in enumerate(checkpoints):
        assert part.count("elites") == 1 and part.count("row") == 1
        elites, row = part.index("elites"), part.index("row")
        assert elites < row < part.index("monitor")
        if k < len(checkpoints) - 1:
            assert elites < part.index("submit") < row


def test_a_resumed_run_extends_the_landscape_of_its_parent():
    first = run_survey(FakeBackend([(50, 5.0)] * 20), ctx=None,
                       params=_params(n_iters=400), monitor=False)
    second = run_survey(FakeBackend([(50, 5.0)] * 20), ctx=None,
                        params=_params(n_iters=400), monitor=False,
                        resume=first.snapshot)
    n = first.landscape.shape[0]
    assert np.array_equal(second.landscape[:n], first.landscape, equal_nan=True)


# ---- move tally -------------------------------------------------------------

def test_the_tally_has_one_row_per_history_row():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert result.moves.shape == (result.history.shape[0], 4,
                                  len(constants.MOVE_COUNTERS))
    assert result.moves.dtype == np.int64


def test_the_seed_row_of_the_tally_is_zero():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert not result.moves[0].any()


def test_each_tally_row_is_the_difference_since_the_last_checkpoint():
    """One proposal per checkpoint and the scripted new niches, not totals."""
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert np.all(result.moves[1:, 0, 0] == 1)
    assert np.all(result.moves[1:, 0, 4] == 50)


def test_the_snapshot_carries_the_cumulative_tally():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert np.array_equal(result.snapshot.moves_total,
                          result.moves.sum(axis=0))
    assert np.array_equal(result.snapshot.moves, result.moves)


def test_a_resumed_run_records_the_tally_of_an_unbroken_one():
    script = [(50, 5.0)] * 20
    whole = run_survey(FakeBackend(script), ctx=None,
                       params=_params(n_iters=800), monitor=False)
    first = run_survey(FakeBackend(script), ctx=None,
                       params=_params(n_iters=400), monitor=False)
    second = run_survey(FakeBackend(script), ctx=None,
                        params=_params(n_iters=400), monitor=False,
                        resume=first.snapshot)
    assert np.array_equal(second.moves, whole.moves)
    assert np.array_equal(second.snapshot.moves_total,
                          whole.snapshot.moves_total)


def test_a_resume_restores_the_tally_counters():
    first = run_survey(FakeBackend([(50, 5.0)] * 20), ctx=None,
                       params=_params(n_iters=400), monitor=False)
    backend = FakeBackend([(50, 5.0)] * 20)
    run_survey(backend, ctx=None, params=_params(n_iters=400), monitor=False,
               resume=first.snapshot)
    assert backend._moves[0, 0] == 8


def test_each_checkpoint_records_its_seconds():
    backend = FakeBackend([(50, 5.0)] * 20)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert len(result.checkpoint_seconds) == result.history.shape[0] - 1
    assert all(s >= 0.0 for s in result.checkpoint_seconds)


# ---- monitor introspection -------------------------------------------------

def test_free_names_trigger_no_extra_read():
    backend = FakeBackend([(50, 5.0)] * 20)

    def watch(iters, n_filled, best_logL):
        backend.calls.append("monitor")

    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert "map" not in backend.calls
    assert "trees" not in backend.calls


def test_the_result_times_the_setup_the_illumination_and_the_finish():
    import time
    backend = FakeBackend([(50, 5.0)] * 20)
    seed, submit, finalize = backend.seed, backend.submit_batch, backend.finalize

    def slow(fn, seconds):
        def wrapped(*args, **kwargs):
            time.sleep(seconds)
            return fn(*args, **kwargs)
        return wrapped
    backend.seed = slow(seed, 0.2)
    backend.submit_batch = slow(submit, 0.02)
    backend.finalize = slow(finalize, 0.1)
    started = time.perf_counter()
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    elapsed = time.perf_counter() - started
    phases = result.phase_seconds
    assert set(phases) == {"setup", "illumination", "finish"}
    assert phases["setup"] >= 0.2
    assert phases["illumination"] >= 10 * 0.02
    assert phases["finish"] >= 0.1
    assert sum(phases.values()) <= elapsed


def test_logl_map_triggers_exactly_one_map_read_per_checkpoint():
    backend = FakeBackend([(50, 5.0)] * 20)
    seen = []

    def watch(iters, logL_map):
        backend.calls.append("monitor")
        seen.append(logL_map)

    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert backend.calls.count("map") == 10
    assert backend.calls.count("monitor") == 10
    assert "trees" not in backend.calls
    assert all(m.shape == (4, 4) for m in seen)


def test_the_elites_are_free_and_cost_no_extra_read():
    backend = FakeBackend([(50, 5.0)] * 20)
    seen = []

    def watch(iters, elite_ij, elite_logL, grid):
        seen.append((elite_ij, elite_logL, grid))

    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert len(seen) == 10
    assert "map" not in backend.calls and "trees" not in backend.calls

    plain = FakeBackend([(50, 5.0)] * 20)
    run_survey(plain, ctx=None, params=_params(), monitor=lambda iters: None)
    assert plain.calls.count("elites") == backend.calls.count("elites")
    ij, logl, grid = seen[-1]
    assert ij.shape == (len(logl), 2) and ij.dtype.kind == "i"
    assert logl.dtype == np.float64
    assert grid == (_STATED_GRID["origin"], _STATED_GRID["cell"])


def test_trees_triggers_exactly_one_state_read_per_checkpoint():
    backend = FakeBackend([(50, 5.0)] * 20)

    def watch(iters, trees):
        backend.calls.append("monitor")

    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert backend.calls.count("trees") == 10
    assert "map" not in backend.calls


def test_kwargs_monitor_buys_the_free_set_only():
    backend = FakeBackend([(50, 5.0)] * 20)
    seen = {}

    def watch(**kw):
        backend.calls.append("monitor")
        seen.update(kw)

    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert "map" not in backend.calls
    assert "trees" not in backend.calls
    assert "logL_map" not in seen
    assert "iters" in seen and "n_filled" in seen


def test_an_unknown_monitor_name_raises_before_any_batch_is_submitted():
    backend = FakeBackend([(50, 5.0)] * 20)

    def watch(iters, n_fillled):        # typo
        pass

    with pytest.raises(ValueError, match="n_fillled"):
        run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert "submit" not in backend.calls


def test_trees_on_a_backend_that_cannot_serve_them_raises_at_setup():
    backend = FakeBackend([(50, 5.0)] * 20, can_read_trees=False)

    def watch(iters, trees):
        pass

    with pytest.raises(ValueError, match="trees"):
        run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert "submit" not in backend.calls


def test_trees_on_a_discrete_device_warns_once_and_still_runs():
    backend = FakeBackend([(50, 5.0)] * 20, unified_memory=False)

    def watch(iters, trees):
        pass

    with pytest.warns(RuntimeWarning, match="unified memory"):
        run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert backend.calls.count("trees") == 10


def test_monitor_is_called_by_keyword_so_order_does_not_matter():
    backend = FakeBackend([(50, 5.0)] * 20)
    seen = []

    def watch(best_logL, iters):        # reversed relative to the vocabulary
        seen.append((iters, best_logL))

    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert [i for i, _ in seen] == [100 * (k + 1) for k in range(10)]


def test_a_raising_monitor_stops_the_run():
    backend = FakeBackend([(50, 5.0)] * 20)

    def watch(iters):
        raise KeyboardInterrupt("stop")

    with pytest.raises(KeyboardInterrupt):
        run_survey(backend, ctx=None, params=_params(), monitor=watch)


def test_the_final_checkpoint_is_flagged():
    backend = FakeBackend([(50, 5.0)] * 20)
    flags = []

    def watch(iters, final):
        flags.append(final)

    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    assert flags == [False] * 9 + [True]


# ---- monitor ordering ------------------------------------------------------

def test_the_next_batch_is_submitted_before_the_monitor_is_called():
    """The device stays busy while the host runs monitor work."""
    backend = FakeBackend([(50, 5.0)] * 20)

    def watch(iters):
        backend.calls.append("monitor")

    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    counts = _submits_before_each_monitor(backend.calls)
    # Checkpoint k sees k+2 submits: its own and the one just queued.  The last
    # checkpoint queues nothing, so its count repeats the previous one.
    assert counts == [2, 3, 4, 5, 6, 7, 8, 9, 10, 10]


def test_the_map_is_read_before_the_next_batch_is_submitted():
    """The next batch mutates the archive, so the read must come first."""
    backend = FakeBackend([(50, 5.0)] * 20)

    def watch(iters, logL_map):
        backend.calls.append("monitor")

    run_survey(backend, ctx=None, params=_params(), monitor=watch)
    for i, name in enumerate(backend.calls):
        if name == "map":
            assert backend.calls[i + 1] in ("submit", "monitor")


# ---- default reporter ------------------------------------------------------

def test_the_default_monitor_writes_to_stderr(capsys):
    backend = FakeBackend([(50, 5.0)] * 20)
    run_survey(backend, ctx=None, params=_params())
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip()


def test_the_default_monitor_reports_a_handful_of_lines(capsys):
    backend = FakeBackend([(50, 5.0)] * 60)
    run_survey(backend, ctx=None, params=_params(n_iters=5000))
    lines = capsys.readouterr().err.strip().splitlines()
    assert 5 <= len(lines) <= 10


def test_the_default_monitor_always_reports_the_last_checkpoint(capsys):
    backend = FakeBackend([(50, 5.0)] * 60)
    result = run_survey(backend, ctx=None, params=_params(n_iters=5000))
    lines = capsys.readouterr().err.strip().splitlines()
    assert str(int(result.history[-1][0])) in lines[-1]


def test_monitor_false_is_silent(capsys):
    backend = FakeBackend([(50, 5.0)] * 20)
    run_survey(backend, ctx=None, params=_params(), monitor=False)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_the_default_monitor_reads_nothing_expensive():
    backend = FakeBackend([(50, 5.0)] * 20)
    run_survey(backend, ctx=None, params=_params())
    assert "map" not in backend.calls
    assert "trees" not in backend.calls


# ---- the closing call ------------------------------------------------------

def test_the_reporter_prints_the_shoreline_at_the_closing_call():
    import io
    from hifuku.analysis import Shoreline
    from hifuku.monitor import default_reporter
    out = io.StringIO()
    report = default_reporter(8, stream=out)
    kw = dict(task=None, iters=800, n_filled=10, best_logL=-1.0,
              coverage=0.0, precision=0.0, final=True)
    report(**kw)
    report(**kw, closing=True, shoreline=Shoreline(1.22, (31, 40), 4.43, 7))
    report(**kw, closing=True, shoreline=Shoreline(2.0, (1, 2), None, 3))
    report(**kw, closing=True, shoreline=None)
    lines = out.getvalue().splitlines()
    assert lines[-3] == ("  shorelines close below z = 1.22 (edge niche "
                         "(31, 40)); gate at z = 4.43")
    assert lines[-2] == "  shorelines close below z = 2.00 (edge niche (1, 2))"
    assert lines[-1] == "  no shoreline for this archive"


def test_shoreline_is_a_costly_name_and_closing_a_free_one():
    from hifuku.monitor import COSTLY_NAMES, FREE_NAMES
    assert "shoreline" in COSTLY_NAMES and "closing" in FREE_NAMES


def test_bind_monitor_reports_a_shoreline_request():
    caps = Capabilities(name="fake", unified_memory=True)

    def watch(iters, shoreline):
        pass

    assert bind_monitor(watch, caps=caps, n_checkpoints=10).wants_shoreline
    assert not bind_monitor(lambda iters: None, caps=caps,
                            n_checkpoints=10).wants_shoreline


#: A context that carries an alignment of ten sites and a model, for the
#: closing call.  The scripted archive holds no trees, so the shoreline of
#: such a survey cannot be computed.
_ALIGNED = SimpleNamespace(alignment=SimpleNamespace(weights=np.ones(10)),
                           model=object())


def test_a_monitor_without_shoreline_gets_no_closing_call():
    calls = []

    def watch(iters, final):
        calls.append(final)

    run_survey(FakeBackend([(50, 5.0)] * 20), ctx=_ALIGNED,
               params=_params(), monitor=watch)
    assert calls.count(True) == 1


def test_no_closing_call_without_an_alignment():
    seen = []

    def watch(closing, shoreline):
        if closing:
            seen.append(shoreline)

    result = run_survey(FakeBackend([(50, 5.0)] * 20), ctx=None,
                        params=_params(), monitor=watch)
    assert seen == [] and result.shoreline is None


def test_a_failing_shoreline_warns_and_keeps_the_result():
    seen = []

    def watch(closing, shoreline):
        if closing:
            seen.append(shoreline)

    with pytest.warns(RuntimeWarning, match="shoreline"):
        result = run_survey(FakeBackend([(50, 5.0)] * 20), ctx=_ALIGNED,
                            params=_params(), monitor=watch)
    assert seen == [None] and result.shoreline is None
    assert result.archive == "archive"


def test_the_shoreline_of_the_final_archive_reaches_the_result(monkeypatch):
    import hifuku.driver as driver
    from hifuku.analysis import Shoreline
    shore = Shoreline(1.5, (0, 0), None, 2)
    monkeypatch.setattr(driver, "_closing_shoreline",
                        lambda archive, ctx, params, n_sites: shore)
    seen = []

    def watch(closing, shoreline, iters):
        if closing:
            seen.append((shoreline, iters))

    result = run_survey(FakeBackend([(50, 5.0)] * 20), ctx=_ALIGNED,
                        params=_params(), monitor=watch)
    assert result.shoreline is shore
    assert seen == [(shore, int(result.history[-1][0]))]


def test_the_gate_height_follows_the_margin():
    from hifuku.driver import _gate_height
    assert _gate_height(_params(logl_margin=15.0), 400) == 15.0
    assert _gate_height(_params(logl_margin=None, logl_margin_coeff=5.0),
                        400) == pytest.approx(100.0)
    assert _gate_height(_params(logl_margin=None, logl_floor=-10.0),
                        400) is None
    assert _gate_height(_params(logl_margin=None, logl_margin_coeff=None),
                        400) is None


# ---- binding ---------------------------------------------------------------

def test_bind_monitor_reports_what_the_callback_wants():
    caps = Capabilities(name="fake", unified_memory=True)

    def watch(iters, logL_map):
        pass

    bound = bind_monitor(watch, caps=caps, n_checkpoints=10)
    assert bound.wants_map
    assert not bound.wants_trees


def test_a_checkpoint_carries_every_free_value():
    cp = Checkpoint(task=None, iters=1, n_filled=2, best_logL=-3.0,
                    coverage=0.1, precision=0.2, halted=False, final=False,
                    elapsed=0.5)
    assert cp.logL_map is None
    assert cp.trees is None


# ---- the engine sizes the run before the driver counts on it ---------------

def _auto_params(**kw):
    """Parameters that leave the shape to the engine."""
    base = dict(n_iters=1000, halt_rule="rate", rate_window=3,
                rate_coverage_eps=1e-3, rate_precision_eps=1e-3,
                logl_margin=100.0, **_STATED_GRID)
    base.update(kw)
    return ArchiveParams.resolve({"n_walkers": "auto",
                                  "checkpoint_every": "auto"}, base)


def test_the_engine_is_asked_for_the_shape_before_anything_is_allocated():
    backend = FakeBackend([(50, 5.0)] * 40, fits_to=4)
    run_survey(backend, ctx=None, params=_auto_params(), monitor=False)
    assert backend.calls.index("fit") < backend.calls.index("prepare")


def test_the_backend_is_prepared_with_the_fitted_shape():
    """Every later call reads the shape, so prepare must not see the word."""
    backend = FakeBackend([(50, 5.0)] * 40, fits_to=4)
    run_survey(backend, ctx=None, params=_auto_params(), monitor=False)
    assert backend.prepared_with.n_walkers == 4
    assert not backend.prepared_with.needs_fitting


def test_the_checkpoint_size_follows_the_fitted_shape():
    """The driver's accounting and the backend's launches must agree.

    A driver that sized its chunks from the unfitted parameters would ask for a
    number of variations the backend cannot make in whole passes.
    """
    backend = FakeBackend([(50, 5.0)] * 40, fits_to=4)
    run_survey(backend, ctx=None, params=_auto_params(), monitor=False)
    fitted = backend.prepared_with
    expected = fitted.passes_per_checkpoint * fitted.variations_per_pass
    assert {n for n, _ in backend.submitted} == {expected}


def test_the_result_reports_the_shape_the_run_actually_had():
    backend = FakeBackend([(50, 5.0)] * 40, fits_to=7)
    result = run_survey(backend, ctx=None, params=_auto_params(),
                        monitor=False)
    assert result.params.n_walkers == 7
    assert result.params.checkpoint_every == backend.prepared_with.checkpoint_every


def test_a_stated_shape_reaches_the_backend_unchanged():
    backend = FakeBackend([(50, 5.0)] * 20, fits_to=4)
    result = run_survey(backend, ctx=None, params=_params(), monitor=False)
    assert result.params.n_walkers == 1
    assert result.params.checkpoint_every == 100


# ---- a budget too short to halt --------------------------------------------

def test_a_budget_shorter_than_the_window_warns():
    """The halt cannot fire, so halt=True would quietly do nothing."""
    backend = FakeBackend([(50, 5.0)] * 20)
    with pytest.warns(RuntimeWarning, match="rate_window"):
        run_survey(backend, ctx=None,
                   params=_params(n_iters=400, rate_window=10), monitor=False)


def test_no_warning_when_the_budget_covers_the_window():
    backend = FakeBackend([(50, 5.0)] * 20)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_survey(backend, ctx=None,
                   params=_params(n_iters=1000, rate_window=10), monitor=False)


def test_no_warning_when_the_halt_is_off():
    """A caller who turned the halt off is not asking for saturation."""
    backend = FakeBackend([(50, 5.0)] * 20)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_survey(backend, ctx=None,
                   params=_params(n_iters=400, rate_window=10, halt=False),
                   monitor=False)


def test_the_warning_names_the_three_ways_out():
    backend = FakeBackend([(50, 5.0)] * 20)
    with pytest.warns(RuntimeWarning) as caught:
        run_survey(backend, ctx=None,
                   params=_params(n_iters=400, rate_window=10), monitor=False)
    message = str(caught[0].message)
    assert "n_iters" in message
    assert "checkpoint_every" in message
    assert "rate_window" in message


def test_the_default_monitor_shows_the_window_filling(capsys):
    """A rate that is not measurable yet reads as progress, not as nan."""
    backend = FakeBackend([(50, 5.0)] * 20)
    with pytest.warns(RuntimeWarning):
        run_survey(backend, ctx=None, params=_params(n_iters=400,
                                                     rate_window=10))
    err = capsys.readouterr().err
    assert "nan" not in err
    assert "halt window" in err
    assert "/10" in err


def test_the_default_monitor_shows_the_rates_once_they_exist(capsys):
    backend = FakeBackend([(50, 5.0)] * 20)
    run_survey(backend, ctx=None, params=_params(n_iters=1000, rate_window=3))
    err = capsys.readouterr().err
    assert "coverage=" in err
    assert "precision=" in err


# ---- the QD-score halt -----------------------------------------------------

#: A stream whose elites improve more and more slowly: new niches and elite
#: gain fall as one over the square of the checkpoint number.  Its QD-score
#: grows ever more slowly and halts inside a budget of ten checkpoints.
_SLOWING = [(int(round(40 / (k * k))), 8.0 / (k * k)) for k in range(1, 40)]

#: The checkpoint of the QD-score tests: the host survey's batch.  At it the
#: guard in doublings, and not HALT_QD_GUARD_VARIATIONS, sets the first
#: checkpoint the rule judges, as on the host engine.
_QD_EVERY = constants.ARCHIVE_BATCH

#: The stream the rate-rule tests above halt on at 700 variations.
_SATURATING = [(50, 5.0)] * 4 + [(0, 0.0)] * 8


@pytest.fixture
def fake_survey():
    """Run a scripted survey under one halt rule and return its result.

    ``split_at`` runs the budget as two calls, the second resuming the first
    after that many checkpoints.  ``n_iters_small`` gives a budget that ends
    while the QD-score still grows.  ``n_checkpoints`` sets the budget in
    checkpoints.  ``parent_without_qd`` resumes from a snapshot that holds no
    QD-score rows.
    """
    import dataclasses
    import warnings

    def run(halt_rule="qd_score", *, force_full_run=False, split_at=None,
            n_iters_small=False, n_checkpoints=20, parent_without_qd=False):
        script = _SATURATING if halt_rule == "rate" else _SLOWING
        every = 100 if halt_rule == "rate" else _QD_EVERY
        if n_iters_small:
            n_checkpoints = 5
        kw = dict(halt_rule=halt_rule, force_full_run=force_full_run,
                  checkpoint_every=every)
        if halt_rule == "qd_score":
            kw.update(rate_window=constants.HALT_RATE_WINDOW,
                      rate_coverage_eps=constants.HALT_RATE_COVERAGE_EPS,
                      rate_precision_eps=constants.HALT_RATE_PRECISION_EPS)
        if parent_without_qd and split_at is None:
            split_at = 3
        if split_at is None:
            return run_survey(FakeBackend(script), ctx=None,
                              params=_params(n_iters=every * n_checkpoints, **kw),
                              monitor=False)
        with warnings.catch_warnings():
            # The first leg is too short to halt, and says so.
            warnings.simplefilter("ignore", RuntimeWarning)
            first = run_survey(FakeBackend(script), ctx=None,
                               params=_params(n_iters=every * split_at, **kw),
                               monitor=False)
        snapshot = first.snapshot
        if parent_without_qd:
            snapshot = dataclasses.replace(snapshot, qd=None)
        return run_survey(
            FakeBackend(script), ctx=None,
            params=_params(n_iters=every * (n_checkpoints - split_at), **kw),
            monitor=False, resume=snapshot)

    return run


def test_each_checkpoint_records_the_sum_count_and_running_minimum(fake_survey):
    result = fake_survey(halt_rule="qd_score", force_full_run=True)
    qd = result.qd
    assert qd.shape == (len(result.landscape), 3)
    assert np.all(np.diff(qd[:, 2]) <= 0.0)        # running minimum
    assert np.all(qd[:, 1] >= 1)


def test_the_sum_is_the_exact_sum_of_the_elites_read(monkeypatch):
    """S, N and m come from the elites the driver reads at each checkpoint."""
    import math
    seen = []
    backend = FakeBackend(_SLOWING)
    read = backend.read_elites

    def spy(handle):
        ij, logl = read(handle)
        seen.append(logl.copy())
        return ij, logl

    monkeypatch.setattr(backend, "read_elites", spy)
    result = run_survey(backend, ctx=None,
                        params=_params(halt_rule="qd_score",
                                       rate_window=constants.HALT_RATE_WINDOW,
                                       rate_coverage_eps=constants.HALT_RATE_COVERAGE_EPS,
                                       rate_precision_eps=constants.HALT_RATE_PRECISION_EPS,
                                       force_full_run=True),
                        monitor=False)
    lowest = math.inf
    for row, logl in zip(result.qd, seen):
        lowest = min(lowest, float(logl.min()))
        assert tuple(row) == (math.fsum(logl), float(logl.size), lowest)


def test_the_survey_halts_where_the_rule_names(fake_survey):
    from hifuku.halt import qd_halts
    result = fake_survey(halt_rule="qd_score")
    v = result.history[:, 0]
    S, N, m = result.qd.T
    first = next(i for i in range(len(v))
                 if qd_halts(v, S, N, m, i, result.params.qd_tau))
    assert result.halted and result.halt_iter == int(v[first])


def test_the_rate_rule_still_halts_as_it_did(fake_survey):
    a = fake_survey(halt_rule="rate")
    assert a.halted  # the existing rate-rule expectations, unchanged
    assert a.halt_iter == 7 * 100


def test_a_restarted_survey_halts_where_an_unbroken_one_does(fake_survey):
    whole = fake_survey(halt_rule="qd_score")
    split = fake_survey(halt_rule="qd_score", split_at=3)
    assert split.halt_iter == whole.halt_iter
    assert np.array_equal(split.qd, whole.qd)


def test_a_budget_that_ends_first_warns_with_the_projections(fake_survey):
    with pytest.warns(RuntimeWarning, match="range, not an estimate|could be fitted"):
        result = fake_survey(halt_rule="qd_score", n_iters_small=True)
    assert not result.halted


def test_a_budget_too_short_for_the_guard_warns_sensibly(fake_survey):
    with pytest.warns(RuntimeWarning) as caught:
        result = fake_survey(halt_rule="qd_score", n_checkpoints=2)
    assert not result.halted
    text = " ".join(str(w.message) for w in caught)
    assert "has not been measured past the guard" in text
    assert "still growing" not in text


def test_a_child_of_a_record_without_qd_rows_decides_on_its_own_rows(fake_survey):
    # The child's first row is its first checkpoint, at 400 variations, so
    # its guard lies past its budget and it warns that it could not halt.
    with pytest.warns(RuntimeWarning, match="past the guard"):
        child = fake_survey(halt_rule="qd_score", parent_without_qd=True,
                            n_checkpoints=10)
    assert child.qd.shape[0] < len(child.history)
    assert child.qd.shape[0] == len(child.history) - 4


def test_an_archive_with_no_elites_leaves_the_qd_rule_undecided():
    import math
    from hifuku.driver import _qd_decision, _qd_row
    rows = [_qd_row(np.array([]), [])]
    for _ in range(5):
        rows.append(_qd_row(np.array([]), rows))
    assert rows[-1] == (0.0, 0.0, math.inf)
    history = [(100 * 2 ** k, 0, 0.0, 0.0, 0.0) for k in range(6)]
    halts, beta, _, _ = _qd_decision(history, rows, 0.25)
    assert halts is False and beta is None


def test_the_qd_series_gives_the_decision_of_the_row_lists_at_every_checkpoint():
    """The survey loop decides on arrays it adds one value to per checkpoint.
    Each decision equals the one made from the row lists, across the arrays'
    growth and from a resumed series whose history is longer than its rows."""
    from hifuku.driver import _QDSeries, _qd_decide, _qd_decision, _qd_row
    rng = np.random.default_rng(7)
    history = [(100 * k, 0, 0.0, 0.0, 0.0) for k in range(5)]   # rows of a parent without qd
    rows = [_qd_row(rng.normal(-1000.0, 5.0, 3), [])]
    history.append((500, 0, 0.0, 0.0, 0.0))
    series = _QDSeries(history, rows)
    for k in range(6, 120):
        history.append((100 * k, 0, 0.0, 0.0, 0.0))
        rows.append(_qd_row(rng.normal(-1000.0, 5.0, 3 + k // 4), rows))
        series.append(history[-1][0], rows[-1])
        want = _qd_decision(history, rows, 0.25)
        got = _qd_decide(*series.arrays(), 0.25)
        assert got[0] == want[0] and got[1] == want[1], k
        np.testing.assert_array_equal(got[2], want[2])
        np.testing.assert_array_equal(got[3], want[3])


def test_the_driver_decision_needs_a_persistent_reading():
    """One low reading at a checkpoint does not halt the rule."""
    from hifuku.driver import _qd_decision
    betas = [0.6, 0.6, 0.6, 0.6, 0.1]
    v = [100.0 * 2 ** k for k in range(len(betas) + 1)]
    q = [1000.0]
    for b in betas:
        q.append(q[-1] * 2.0 ** b)
    history = [(x, 1, 0.0, 0.0, 0.0) for x in v]
    rows = [(s, 1.0, 0.0) for s in q]
    assert _qd_decision(history, rows, 0.25)[0] is False


def test_the_snapshot_carries_the_qd_rows(fake_survey):
    result = fake_survey(halt_rule="qd_score")
    assert np.array_equal(result.snapshot.qd, result.qd)


def test_no_budget_warning_when_the_survey_halts():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = run_survey(FakeBackend(_SLOWING), ctx=None,
                            params=_params(
                                n_iters=20 * _QD_EVERY, checkpoint_every=_QD_EVERY,
                                halt_rule="qd_score",
                                rate_window=constants.HALT_RATE_WINDOW,
                                rate_coverage_eps=constants.HALT_RATE_COVERAGE_EPS,
                                rate_precision_eps=constants.HALT_RATE_PRECISION_EPS),
                            monitor=False)
    assert result.halted


def test_the_default_monitor_reports_beta_under_the_qd_score_rule(capsys):
    run_survey(FakeBackend(_SLOWING), ctx=None,
               params=_params(halt_rule="qd_score", n_iters=10 * _QD_EVERY,
                              checkpoint_every=_QD_EVERY,
                              rate_window=constants.HALT_RATE_WINDOW,
                              rate_coverage_eps=constants.HALT_RATE_COVERAGE_EPS,
                              rate_precision_eps=constants.HALT_RATE_PRECISION_EPS,
                              force_full_run=True))
    err = capsys.readouterr().err
    assert "beta=" in err
    assert "beta (guard)" in err
    assert "coverage=" not in err


def test_a_monitor_can_name_beta():
    seen = []

    def watch(iters, beta):
        seen.append(beta)

    run_survey(FakeBackend(_SLOWING), ctx=None,
               params=_params(halt_rule="qd_score", n_iters=10 * _QD_EVERY,
                              checkpoint_every=_QD_EVERY,
                              rate_window=constants.HALT_RATE_WINDOW,
                              rate_coverage_eps=constants.HALT_RATE_COVERAGE_EPS,
                              rate_precision_eps=constants.HALT_RATE_PRECISION_EPS,
                              force_full_run=True),
               monitor=watch)
    assert seen[0] is None
    assert all(isinstance(b, float) for b in seen[4:])


# ---------------------------------------------------------------------------
# The log-likelihood gate scales with the alignment


class _Aln:
    """The one attribute the gate reads from an alignment."""

    def __init__(self, weights):
        self.weights = np.asarray(weights)


class _Ctx:
    def __init__(self, weights):
        self.alignment = _Aln(weights)


class TestScaledGate:
    """A fixed margin is a loose gate on a short alignment and a tight one on a
    long alignment, so the default scales with the square root of the sites.

    These build ArchiveParams directly.  The ``_params`` helper above pins a
    fixed ``logl_margin`` for the other driver tests, which is the setting these
    exist to compare against.

    Ref: kishino1989logl equation 12, verified in
    docs/theory/algebra/kishino1989logl-margin-scaling.py.
    """

    def test_the_margin_grows_as_the_square_root_of_the_sites(self):
        from hifuku.driver import _floor

        p = ArchiveParams()
        margins = {n: -_floor(p, 0.0, n) for n in (100, 400, 1600)}
        # Four times the sites is twice the margin.
        assert margins[400] == pytest.approx(2 * margins[100])
        assert margins[1600] == pytest.approx(2 * margins[400])

    def test_the_default_reproduces_the_old_fixed_margin_at_400_sites(self):
        from hifuku.driver import _floor

        from tests.tolerances import ARCHIVE_LOGL_MARGIN

        assert -_floor(ArchiveParams(), 0.0, 400) == pytest.approx(ARCHIVE_LOGL_MARGIN)

    def test_an_explicit_margin_overrides_the_scaling(self):
        from hifuku.driver import _floor

        p = ArchiveParams(logl_margin=100.0)
        assert -_floor(p, 0.0, 75) == pytest.approx(100.0)
        assert -_floor(p, 0.0, 5000) == pytest.approx(100.0)

    def test_a_floor_overrides_both(self):
        from hifuku.driver import _floor

        p = ArchiveParams(logl_margin_coeff=None, logl_floor=-500.0)
        assert _floor(p, 0.0, 5000) == pytest.approx(-500.0)

    def test_the_gate_turns_off_when_nothing_is_set(self):
        from hifuku.driver import _floor

        p = ArchiveParams(logl_margin_coeff=None)
        assert _floor(p, 0.0, 5000) == float("-inf")

    def test_the_site_count_comes_from_the_alignment(self):
        from hifuku.driver import _site_count

        assert _site_count(_Ctx([1, 1, 3])) == 5

    def test_a_context_without_an_alignment_reports_one_site(self):
        """The driver holds the context only to pass it on, so it tolerates one
        that carries no alignment.  Tests drive scripted backends that evaluate
        no likelihood, where no gate can bind."""
        from hifuku.driver import _site_count

        assert _site_count(None) == 1


class TestTheReporterSaysWhichSurveyItIsReporting:
    """A batch writes many genes to one stream, and each block names its gene.

    The statistics of one gene look like the statistics of any other. A reader of
    a batch log matches a block of numbers to a survey by the heading above it.
    """

    class _Task:
        def __init__(self, gene, chart):
            self.gene, self.chart = gene, chart

    def _lines(self, task, n_checkpoints=2):
        """The reporter's output for a run, as a list of lines."""
        import io

        from hifuku.monitor import default_reporter

        out = io.StringIO()
        report = default_reporter(n_checkpoints, rate_window=1, stream=out)
        for i in range(n_checkpoints):
            report(task=task, iters=100 * (i + 1), n_filled=3, best_logL=-1.5,
                   coverage=0.5, precision=0.25, final=i == n_checkpoints - 1)
        return out.getvalue().splitlines()

    def test_the_gene_and_the_chart_head_the_block(self):
        lines = self._lines(self._Task("TIGR02390", 0))
        assert lines[0] == "surveying TIGR02390 on chart 0:"

    def test_the_heading_comes_before_any_statistics(self):
        lines = self._lines(self._Task("PF01194", 2))
        assert "PF01194" in lines[0]
        assert all("iters=" in line for line in lines[1:])

    def test_one_heading_a_run_and_no_more(self):
        lines = self._lines(self._Task("PF01194", 0), n_checkpoints=8)
        assert sum("surveying" in line for line in lines) == 1

    def test_each_gene_of_a_batch_gets_its_own_heading(self):
        """A batch builds one reporter a gene, so each run heads its own block."""
        first = self._lines(self._Task("TIGR02390", 0))
        second = self._lines(self._Task("PF01194", 0))
        assert first[0] != second[0]
        assert "TIGR02390" in first[0] and "PF01194" in second[0]

    def test_a_run_with_no_task_is_still_headed(self):
        """A caller driving one survey directly passes no task to name."""
        lines = self._lines(None)
        assert lines[0] == "surveying:"
        assert "iters=" in lines[1]

    def test_the_heading_reaches_a_reader_before_the_run_ends(self):
        """It is flushed, so a log shows which gene is running while it runs."""
        import io

        from hifuku.monitor import default_reporter

        flushes = []

        class _Watched(io.StringIO):
            def flush(self):
                flushes.append(self.getvalue())

        out = _Watched()
        report = default_reporter(8, rate_window=1, stream=out)
        report(task=self._Task("TIGR02390", 0), iters=1, n_filled=0,
               best_logL=-1.0, coverage=0.5, precision=0.5, final=False)
        assert flushes and "TIGR02390" in flushes[0]
