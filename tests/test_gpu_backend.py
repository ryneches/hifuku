"""What is true of the device backend and not of the host one.

``test_backend`` holds the protocol, and runs every test in it against both
backends.  This file is the device's halo: the capabilities it declares, and the
failure modes only a device can reach.

Two claims carry most of the weight.

``rate_window`` controls the rate halt on this engine, so a user who tunes it
sees the halt move.  The driver applies both halt rules, the trailing window of
``rate_window`` checkpoints and the growth of the QD-score.  Each engine records
the rows that each rule reads.  This gives ``rate_window``,
``rate_coverage_eps``, ``rate_precision_eps`` and ``qd_tau`` one meaning on
either engine.

The other is that nothing in the submit path synchronizes the device.  The core
suite asks whether the backend calls its own ``sync``; only here can the
question be put to ``cuda.synchronize`` itself.

CUDA required; skipped otherwise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA required")

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.backend import Capabilities, RunContext
from hifuku.driver import windowed_rates
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"

pytestmark = cuda_required


@pytest.fixture(scope="module")
def setup():
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    triangle = AnchorTriangle.from_anchors(r1, r2, r3)
    return {"tt": tt, "alns": alns, "r1": r1, "r2": r2, "r3": r3,
            "triangle": triangle}


@pytest.fixture
def ctx(setup):
    s = setup
    return RunContext(anchors=(s["r1"], s["r2"], s["r3"]),
                      alignment=s["alns"]["A"], model=jc69(),
                      start_trees=[s["r1"]], triangle=s["triangle"],
                      taxon_table=s["tt"])


def _params(**kw):
    base = dict(cell=0.125, n_iters=8192, seed=0, n_walkers=64, walk_steps=1,
                checkpoint_every=512, logl_margin=15.0)
    base.update(kw)
    return ArchiveParams(**base)


def _backend():
    from hifuku.gpu_backend import CudaBackend
    return CudaBackend()


# ---- protocol conformance --------------------------------------------------
#
# That this backend satisfies the protocol is asserted in ``test_backend``,
# which runs the protocol suite over every backend.  What is left here is what
# only the device backend claims.

def test_the_device_declares_float32_for_everything_it_stores():
    """The pool holds each fitness as float32, the packed state holds float32
    branch lengths, and the residual is read from those lengths."""
    assert dict(_backend().caps.precision) == {
        "logL": "float32", "z": "float32", "edge_len": "float32"}


def test_cuda_capabilities_name_the_device():
    caps = _backend().caps
    assert isinstance(caps, Capabilities)
    assert caps.name == "numba-cuda"
    assert caps.can_read_trees is True
    assert isinstance(caps.unified_memory, bool)


def test_cuda_defaults_leave_the_walker_count_to_the_device():
    """What one walker costs runs with the gene, so no one count suits a batch."""
    from hifuku.constants import ARCHIVE_WALK_K
    from hifuku.params import AUTO
    defaults = _backend().caps.defaults
    assert defaults["n_walkers"] == AUTO
    assert defaults["checkpoint_every"] == AUTO
    assert defaults["walk_steps"] == ARCHIVE_WALK_K


def test_the_fitted_cadence_is_eight_passes_per_checkpoint():
    """Eight passes between checkpoints, whatever the device turns out to hold."""
    from hifuku.params import ArchiveParams
    p = ArchiveParams.resolve(_backend().caps.defaults)
    for walkers in (17, 161, 512):
        assert p.fitted(walkers).passes_per_checkpoint == 8


def test_the_tuned_walker_count_reproduces_the_tuned_cadence():
    """A gene that fits keeps the shape the constants describe."""
    from hifuku.constants import ARCHIVE_CHECKPOINT_EVERY, ARCHIVE_WALK_M
    from hifuku.params import ArchiveParams
    p = ArchiveParams.resolve(_backend().caps.defaults).fitted(ARCHIVE_WALK_M)
    assert p.n_walkers == ARCHIVE_WALK_M
    assert p.checkpoint_every == ARCHIVE_CHECKPOINT_EVERY


# ---- the device sizes the run to itself ------------------------------------

def test_the_fit_answers_with_a_count(ctx):
    """A small gene on a real device: the fit reaches the stated waves.

    One walker is one block, and throughput rises with the walker count only
    until the device holds every walker at once.  A gene small enough that
    memory never binds is therefore given a whole number of those waves rather
    than the largest count that fits, and this reads back the wave the device
    reports.
    """
    from hifuku.constants import ARCHIVE_WALK_M, DEVICE_WALK_WAVES
    from hifuku.params import ArchiveParams
    backend = _backend()
    # The driver settles the cell before it asks an engine for anything, so a
    # test that calls the engine straight has to do the same.
    fitted = backend.fit(ctx, ArchiveParams.resolve(backend.caps.defaults,
                                                    {"cell": 0.125}))
    assert not fitted.needs_fitting
    wave = backend._walker_wave()
    assert fitted.n_walkers == min(ARCHIVE_WALK_M, DEVICE_WALK_WAVES * wave)


def test_the_fit_leaves_a_stated_count_alone(ctx):
    """Explicit is law: a count the caller named is not measured away."""
    from hifuku.params import ArchiveParams
    backend = _backend()
    stated = ArchiveParams.resolve(backend.caps.defaults,
                                   {"n_walkers": 7, "cell": 0.125})
    assert backend.fit(ctx, stated).n_walkers == 7


def test_a_taxon_count_the_device_cannot_hold_is_refused(ctx):
    """A gene too large for the device at any shape is named, not fitted."""
    from hifuku.chain_tree import fit_walker_count
    with pytest.raises(ValueError, match="at any walker count"):
        fit_walker_count(1 << 30, 200000, 5000, 20, n_niche=400 * 400)


def test_preparing_an_unsized_run_is_refused(ctx):
    """The shape must be settled before anything is allocated against it."""
    from hifuku.params import ArchiveParams
    backend = _backend()
    unsized = ArchiveParams.resolve(backend.caps.defaults)
    with pytest.raises(ValueError, match="backend.fit"):
        backend.prepare(ctx, unsized)


# ---- reading the archive back ----------------------------------------------
#
# The device archive holds one flat tree per niche over the whole allocation,
# which at the default cell and extent over a few thousand taxa is several
# gibibytes.  A survey occupies a small part of it.  Copying the whole thing to
# read the occupied part costs that much again, and on a device that shares the
# host's memory it comes from the pool the run is already filling.  A ``trees``
# monitor would pay it at every checkpoint.


def _seeded_cuda(ctx, **kw):
    """Build, fit, prepare and seed a device backend for one short survey."""
    backend = _backend()
    params = backend.fit(ctx, _params(**kw))
    handle = backend.prepare(ctx, params)
    backend.seed(handle)
    backend.sync()
    return backend, handle


def test_read_elites_matches_finalize(ctx):
    backend, handle = _seeded_cuda(ctx)
    ij, logl = backend.read_elites(handle)
    archive = backend.finalize(handle)
    keys = sorted(archive.keys)
    assert [tuple(x) for x in ij] == keys
    assert np.allclose(logl, [archive.elites[k].logL for k in keys])


class _CopySpy:
    """A device array that records the element count of each host copy."""

    def __init__(self, array, sizes):
        self._array, self._sizes = array, sizes

    def __getitem__(self, key):
        return _CopySpy(self._array[key], self._sizes)

    def copy_to_host(self):
        self._sizes.append(self._array.size)
        return self._array.copy_to_host()


def _searched_cuda(ctx):
    """A device backend after the seed and two batches of variation."""
    backend, handle = _seeded_cuda(ctx)
    keys = _keys(backend, handle)
    for _ in range(2):
        backend.submit_batch(handle, keys, 4 * handle.params.n_walkers,
                             logl_floor=-np.inf)
    backend.sync()
    return backend, handle


def test_the_occupied_read_copies_only_the_occupied_slots(ctx):
    """A checkpoint read moves the slots that hold an elite, not the pool."""
    from hifuku.gpu_archive import occupied_slots
    backend, handle = _searched_cuda(ctx)
    dev = handle.archive_dev
    n_slots = occupied_slots(dev)
    assert 0 < n_slots < dev["capacity"]
    sizes = []
    saved = {name: dev[name] for name in ("niche", "fitness")}
    try:
        for name in saved:
            dev[name] = _CopySpy(saved[name], sizes)
        backend._occupied(handle)
    finally:
        dev.update(saved)
    assert sizes == [n_slots, n_slots]
    backend.finalize(handle)


def test_the_occupied_read_equals_a_read_of_the_whole_pool(ctx):
    """The slots, niches and fitness are those of a copy of the whole pool."""
    from hifuku.gpu_archive import occupied_slots
    from hifuku.gpu_backend import _OCCUPIED
    backend, handle = _searched_cuda(ctx)
    dev = handle.archive_dev
    n_slots = occupied_slots(dev)
    niches = dev["niche"].copy_to_host()[:n_slots]
    fits = dev["fitness"].copy_to_host()[:n_slots]
    live = fits > _OCCUPIED
    slots, got_niches, got_fits = backend._occupied(handle)
    assert np.array_equal(slots, np.nonzero(live)[0])
    assert slots.dtype == np.int32
    assert np.array_equal(got_niches, niches[live])
    assert np.array_equal(got_fits, fits[live])
    assert got_fits.dtype == np.float32
    ij, logl = backend.read_elites(handle)
    archive = backend.finalize(handle)
    keys = sorted(archive.keys)
    assert [tuple(x) for x in ij] == keys
    assert np.array_equal(logl, [archive.elites[k].logL for k in keys])


# ---- the move tally ----------------------------------------------------------

def _keys(backend, handle):
    """The niche keys the driver would draw parents from after the seed."""
    keys = backend.read_keys(handle, 0)
    backend.read_stats(handle)
    return keys


def _tally_after_batches(ctx, seed):
    """Seed a backend, submit two batches and return its move tally."""
    backend, handle = _seeded_cuda(ctx, seed=seed)
    keys = _keys(backend, handle)
    for _ in range(2):
        backend.submit_batch(handle, keys, 4 * handle.params.n_walkers,
                             logl_floor=-np.inf)
    backend.sync()
    return backend.read_stats(handle).moves


def test_the_move_tally_accounts_for_every_proposal(ctx):
    backend, handle = _seeded_cuda(ctx)
    backend.submit_batch(handle, _keys(backend, handle),
                         4 * handle.params.n_walkers, logl_floor=-np.inf)
    backend.sync()
    moves = backend.read_stats(handle).moves
    total = moves[:, 0].sum()
    assert total == 4 * handle.params.n_walkers * handle.params.walk_steps
    outcomes = moves[:, 1:7].sum()
    assert outcomes == total            # each proposal has exactly one outcome
    assert (moves[:, 7] >= 0).all()     # gain is never negative


def test_the_move_tally_is_consistent_per_move_under_a_finite_floor(ctx):
    """Each move row of the tally is consistent with itself.

    The floor is finite and each walker takes several steps, so the
    below-floor count and the parent_top band both take part.
    """
    backend, handle = _seeded_cuda(ctx, walk_steps=4)
    keys = _keys(backend, handle)
    floor = backend.read_stats(handle).best - 5.0
    for _ in range(2):
        backend.submit_batch(handle, keys, 4 * handle.params.n_walkers,
                             logl_floor=floor)
    backend.sync()
    moves = backend.read_stats(handle).moves
    # Each step of a walk is one variation, so the count is the one asked for.
    assert moves[:, 0].sum() == 2 * 4 * handle.params.n_walkers
    assert moves[:, 2].sum() > 0          # the floor rejected some candidates
    for row in moves.tolist():
        proposals, parent_top = row[0], row[8]
        assert 0 <= parent_top <= proposals
        assert sum(row[1:7]) == proposals   # one outcome per proposal
        sum_di2, sum_dj2, sum_didj = row[11], row[12], row[13]
        assert sum_di2 >= 0 and sum_dj2 >= 0
        assert sum_didj ** 2 <= sum_di2 * sum_dj2   # Cauchy-Schwarz


def test_the_move_tally_repeats_under_the_same_seed(ctx):
    a = _tally_after_batches(ctx, seed=3)
    b = _tally_after_batches(ctx, seed=3)
    assert np.array_equal(a, b)


class _RecordingState:
    """A device state array that records which rows were asked for."""

    def __init__(self, rows):
        self._rows = np.asarray(rows, dtype=np.float32)
        self.asked = []

    def __getitem__(self, flat):
        if isinstance(flat, slice):
            self.asked.append(("block", flat.start, flat.stop))
            return _RecordingRow(self._rows[flat])
        self.asked.append(int(flat))
        return _RecordingRow(self._rows[flat])

    def copy_to_host(self):
        self.asked.append("all")
        return self._rows.copy()


class _RecordingRow:
    def __init__(self, row):
        self._row = row

    def copy_to_host(self):
        return self._row.copy()


def test_only_the_occupied_rows_are_read_back():
    """Scattered slots: the span between them is not worth dragging in."""
    from hifuku.gpu_backend import _each_state
    state = _RecordingState(np.arange(40 * 6, dtype=np.float32).reshape(40, 6))
    got = list(_each_state(state, [3, 17, 31]))
    assert [flat for flat, _row in got] == [3, 17, 31]
    assert state.asked == [3, 17, 31]
    assert "all" not in state.asked


def test_slots_in_a_run_are_read_back_in_one_copy():
    """The usual case: slots are handed out in order and read back in order.

    One transfer a row is most of what a readback of thousands costs, so a run
    of them is copied together.
    """
    from hifuku.gpu_backend import _each_state
    state = _RecordingState(np.arange(40 * 6, dtype=np.float32).reshape(40, 6))
    slots = list(range(12))
    got = list(_each_state(state, slots))
    assert [flat for flat, _row in got] == slots
    assert state.asked == [("block", 0, 12)]


def test_a_long_run_is_read_back_in_blocks():
    from hifuku.gpu_backend import _each_state
    rows = np.arange(300 * 4, dtype=np.float32).reshape(300, 4)
    state = _RecordingState(rows)
    got = list(_each_state(state, list(range(300)), block=100))
    assert [flat for flat, _row in got] == list(range(300))
    assert state.asked == [("block", 0, 100), ("block", 100, 200),
                           ("block", 200, 300)]
    for flat, row in got:
        assert np.array_equal(row, rows[flat])


def test_the_rows_read_back_are_the_rows_asked_for():
    from hifuku.gpu_backend import _each_state
    rows = np.arange(40 * 6, dtype=np.float32).reshape(40, 6)
    state = _RecordingState(rows)
    for flat, row in _each_state(state, [3, 17, 31]):
        assert np.array_equal(row, rows[flat])


def test_reading_nothing_back_touches_nothing():
    from hifuku.gpu_backend import _each_state
    state = _RecordingState(np.zeros((40, 6), dtype=np.float32))
    assert list(_each_state(state, [])) == []
    assert state.asked == []


def test_submit_batch_does_not_synchronize_the_device(ctx, monkeypatch):
    """The driver queues the next chunk before the monitor runs.

    The core suite asks whether the backend calls its own ``sync``.  This asks
    the stronger device question, whether anything in the submit path reaches
    ``cuda.synchronize``, which would idle the device between chunks even
    though the backend never called ``sync`` itself.
    """
    b = _backend()
    h = b.prepare(ctx, _params())
    b.seed(h)
    b.sync()

    calls = []
    real = cuda.synchronize
    monkeypatch.setattr(cuda, "synchronize", lambda *a, **k: calls.append(1))
    try:
        b.submit_batch(h, b.read_keys(h, 0), 512, float("-inf"))
    finally:
        monkeypatch.setattr(cuda, "synchronize", real)
    assert calls == []


# ---- the halt, and the parameters that steer it ----------------------------

def test_rate_window_changes_the_gpu_halt():
    """A wider window requires more quiet checkpoints, so the halt moves."""
    from hifuku.gpu_walk import run_archive_gpu
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    tri = AnchorTriangle.from_anchors(r1, r2, r3)

    def run(rate_window):
        return run_archive_gpu(
            r1, r2, r3, alns["A"], jc69(), [r1], tri, tt,
            cell=0.125, seed=0, n_iters=200_000, logl_margin=15.0,
            halt_rule="rate", rate_window=rate_window)

    short, long = run(2), run(12)
    # A longer window needs more quiet checkpoints in a row, so it halts later
    # or does not reach saturation inside the budget at all.  Either outcome
    # shows that the parameter reaches the halt.
    assert short.converged, "the short window must saturate inside the budget"
    assert not long.converged or long.halt_iter > short.halt_iter


def test_the_gpu_history_holds_windowed_rates():
    """The coverage column holds the trailing-window rate.

    Recompute the column from the filled counts in the history and compare.  The
    CPU survey stores the same quantity, and the thresholds are tuned against
    it, so the two engines can be read on one scale.
    """
    from hifuku.constants import HALT_RATE_WINDOW
    from hifuku.gpu_walk import run_archive_gpu
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    tri = AnchorTriangle.from_anchors(r1, r2, r3)
    res = run_archive_gpu(r1, r2, r3, alns["A"], jc69(), [r1], tri, tt,
                          cell=0.125, seed=0, n_iters=100_000, logl_margin=15.0,
                          halt_rule="rate")

    h = res.history
    n_filled = h[:, 1]
    cp_new = list(np.diff(n_filled))
    for row in range(1, h.shape[0]):
        want, _ = windowed_rates(cp_new[:row], [0.0] * row, 1.0,
                                 HALT_RATE_WINDOW, n_filled[row])
        got = h[row, 3]
        if np.isnan(want):
            assert np.isnan(got), row
        else:
            assert got == pytest.approx(want, rel=1e-9), row


def test_one_halt_rule_has_one_set_of_constants():
    """The rate halt reads rate_window and the two epsilons, and nothing else."""
    from hifuku import constants
    assert not hasattr(constants, "ARCHIVE_STREAM_CHECK")
    assert not hasattr(constants, "ARCHIVE_STREAM_HALT")


def test_run_archive_gpu_still_returns_an_archive_result():
    from hifuku.driver import ArchiveResult
    from hifuku.gpu_walk import run_archive_gpu
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    tri = AnchorTriangle.from_anchors(r1, r2, r3)
    res = run_archive_gpu(r1, r2, r3, alns["A"], jc69(), [r1], tri, tt,
                          cell=0.125, seed=0, n_iters=20_000, logl_margin=15.0,
                          converge=False)
    assert isinstance(res, ArchiveResult)
    assert res.archive.n_filled > 0
    assert res.history.shape[1] == 5


def test_a_full_archive_warns_and_still_finalizes(ctx, monkeypatch):
    """An archive that fills reports it and hands back what it holds.

    The warning is raised from ``finalize``, which also warns about reaching the
    allocation edge.  A function-local import of ``warnings`` for that second
    warning once made the module-level name local to the whole function, so this
    path raised UnboundLocalError instead of warning, and no test reached it
    because none of them filled an archive.
    """
    from hifuku.params import ArchiveParams

    backend = _backend()
    params = backend.fit(ctx, ArchiveParams.resolve(
        backend.caps.defaults,
        {"cell": 0.02, "n_iters": 4096, "logl_margin": 40.0,
         "converge": False}))
    handle = backend.prepare(ctx, params)
    # Leave room for a couple of niches and no more.
    handle.archive_dev["capacity"] = 2

    backend.seed(handle)
    backend.sync()
    keys = backend.read_keys(handle, 0)
    backend.submit_batch(handle, keys, 2048, float("-inf"))
    backend.sync()

    from hifuku.gpu_archive import saturated
    if saturated(handle.archive_dev) == 0:
        pytest.skip("this run did not reach more niches than the pool holds")

    with pytest.warns(RuntimeWarning, match="elite archive filled"):
        archive = backend.finalize(handle)
    assert archive.n_dropped > 0
    assert archive.saturated
    assert archive.n_filled > 0


def test_a_short_leg_resumed_from_a_long_one_keeps_every_elite(ctx):
    """The pool of a resumed survey holds what it restores as well as what it finds.

    A pool is sized to the niches a run can reach, which a fresh run bounds by
    its budget.  A resumed run also places every elite of the leg it continues,
    and a leg can be given a budget far smaller than what the earlier legs found.
    Sized by the budget alone, a one-checkpoint leg after a forty-checkpoint one
    held 257 of 4930 elites and dropped the rest.
    """
    import warnings

    from hifuku.driver import run_survey

    backend = _backend()
    shape = dict(cell=0.002, n_walkers=32, walk_steps=1, checkpoint_every=256,
                 logl_margin=200.0, force_full_run=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        long_leg = run_survey(backend, ctx, _params(n_iters=20 * 256, **shape),
                              monitor=False)
        short_leg = run_survey(backend, ctx, _params(n_iters=256, **shape),
                               monitor=False, resume=long_leg.snapshot)
    assert long_leg.archive.n_filled > 2 * 256
    assert short_leg.archive.n_dropped == 0
    assert set(long_leg.archive.keys) <= set(short_leg.archive.keys)


def test_finalize_reads_each_residual_from_the_device(ctx, monkeypatch):
    """The kernel measures the residual of every candidate it writes.

    So finalize reads each residual back from the pool and measures no elite on
    the host.  Measuring 2882 elites of 1957 taxa again on the host took about
    6 s, most of a finalize, to recompute numbers the device already held.
    """
    import hifuku.archive as archive_module
    import hifuku.gpu_backend as backend_module

    def refuse(*_args, **_kwargs):
        raise AssertionError("finalize measured an elite on the host")

    b = _backend()
    h = b.prepare(ctx, _params(walk_steps=4))
    b.seed(h)
    b.sync()
    b.submit_batch(h, b.read_keys(h, 0), 16 * 64 * 4, float("-inf"))
    b.sync()
    # Both names, because the backend may hold its own binding of the function.
    monkeypatch.setattr(archive_module, "locate_tree", refuse)
    monkeypatch.setattr(backend_module, "locate_tree", refuse, raising=False)
    assert b.finalize(h).n_filled > 1


def test_a_device_residual_agrees_with_the_host_reading_of_its_tree(ctx):
    """The two engines read one tree at the precisions their capabilities declare.

    The device adds runs of edges and reads the anchors' split lengths at
    float32, and the host works at float64, so the two residuals differ in the
    last places.  The tolerance comes from those two declared precisions, through
    the bound in ``hifuku.precision.z_squared_tolerance``.
    """
    from hifuku.cpu_backend import CpuBackend
    from hifuku.precision import z_squared_tolerance

    b = _backend()
    h = b.prepare(ctx, _params(walk_steps=4))
    b.seed(h)
    b.sync()
    b.submit_batch(h, b.read_keys(h, 0), 16 * 64 * 4, float("-inf"))
    b.sync()
    archive = b.finalize(h)
    assert archive.n_filled > 1
    device = b.caps.precision["z"]
    host = CpuBackend().caps.precision["z"]
    for key in archive.keys:
        z2, bound = z_squared_tolerance(archive.tree_at(key), ctx.triangle,
                                        ctx.taxon_table, device, host)
        z_device = archive.elites[key].z
        assert abs(z_device * z_device - z2) <= bound


def test_a_resumed_elite_keeps_the_residual_it_was_saved_with(ctx):
    """A resume places the residual each elite carries, and finalize returns it."""
    from hifuku.driver import run_survey

    b = _backend()
    first = run_survey(b, ctx, _params(n_iters=2048, walk_steps=2,
                                       force_full_run=True),
                       monitor=False)
    arch = first.archive
    h = b.prepare(ctx, first.params, n_restored=arch.n_filled)
    b.resume(h, arch, first.snapshot.rng)
    b.sync()
    back = b.finalize(h)
    assert set(back.keys) == set(arch.keys)
    for key in arch.keys:
        assert back.elites[key].z == arch.elites[key].z


def test_a_resumed_pool_holds_each_restored_elite_in_canonical_form(ctx):
    """A resume packs each stored tree into the pool as the kernel writes one.

    An unbroken survey walks from the pool rows the kernel wrote, which are
    canonical.  A resumed survey walks from the rows that ``resume`` packs from
    the snapshot archive, so each of those rows must be the canonical state of
    the tree the archive holds in that niche.
    """
    from hifuku.driver import run_survey
    from hifuku.gpu_walk import flatten_host
    from hifuku.tree_io import canonical

    b = _backend()
    first = run_survey(b, ctx, _params(n_iters=2048, walk_steps=2,
                                       force_full_run=True),
                       monitor=False)
    arch = first.archive
    h = b.prepare(ctx, first.params, n_restored=arch.n_filled)
    b.resume(h, arch, first.snapshot.rng)
    b.sync()

    n_nodes = h.chains.n_nodes
    n_off, n_side, _grid_lo, _sink = h.grid
    slots, niches, _fits = b._occupied(h)
    rows = h.archive_dev["state"].copy_to_host()[slots]
    assert len(rows) == arch.n_filled > 1
    for row, flat in zip(rows, niches):
        key = (int(flat) // n_side - n_off, int(flat) % n_side - n_off)
        tree = canonical(arch.tree_at(key), h.canon)
        want = flatten_host(tree.parent, tree.left_child, tree.right_child,
                            tree.edge_len, n_nodes)
        # The root carries no edge, so its length slot is left out.
        assert np.array_equal(row[:4 * n_nodes - 1], want[:4 * n_nodes - 1])


def test_every_tree_in_the_device_pool_is_in_canonical_form(ctx):
    """The pool holds each elite under the numbering a stored archive gives it.

    A walk rewires nodes in place and never renumbers them.  A resume places
    trees read back from storage, which are canonical.  If the pool held the
    numbering a walk left, a resumed survey would walk other node indices than
    an unbroken one and the two would diverge.  The seeds and every candidate
    the kernel writes must both arrive in canonical form.
    """
    from hifuku.gpu_walk import _tree_from_state, flatten_host
    from hifuku.tree_io import canonical

    b = _backend()
    h = b.prepare(ctx, _params(walk_steps=4))
    b.seed(h)
    b.sync()
    b.submit_batch(h, b.read_keys(h, 0), 16 * 64 * 4, float("-inf"))
    b.sync()

    n_nodes, n_leaves = h.chains.n_nodes, h.chains.n_leaves
    slots, _niches, _fits = b._occupied(h)
    rows = h.archive_dev["state"].copy_to_host()[slots]
    assert len(rows) > 1
    for row in rows:
        tree = _tree_from_state(row, h.canon, n_nodes, n_leaves,
                                ctx.taxon_table)
        form = canonical(tree, h.canon)
        want = flatten_host(form.parent, form.left_child, form.right_child,
                            form.edge_len, n_nodes)
        # The root carries no edge, so its length slot is left out.
        assert np.array_equal(row[:4 * n_nodes - 1], want[:4 * n_nodes - 1])


def _qd_rows_and_elites_read(backend, ctx, monkeypatch):
    """Run one short survey and return its QD-score rows and each elite read."""
    from hifuku.driver import run_survey

    seen = []
    read = backend.read_elites

    def spy(handle):
        ij, logl = read(handle)
        seen.append(np.array(logl, dtype=np.float64))
        return ij, logl

    monkeypatch.setattr(backend, "read_elites", spy)
    result = run_survey(backend, ctx, _params(n_iters=4096, converge=False),
                        monitor=False)
    assert result.qd.shape == (len(result.landscape), 3)
    return result.qd, seen


def test_the_host_and_device_record_qd_rows_by_one_computation(ctx,
                                                                monkeypatch):
    """Both engines reduce the elites they report to ``(S, N, m)`` the same way.

    The driver computes each row on the host, from the elite log-likelihoods
    it reads at the checkpoint.  On either engine, each row is the exact sum,
    the count and the running minimum of those values, to the last bit.  The
    two engines walk differently, so their elites differ.  The computation
    that turns elites into rows does not.
    """
    import math

    from hifuku.cpu_backend import CpuBackend

    for backend in (CpuBackend(), _backend()):
        qd, seen = _qd_rows_and_elites_read(backend, ctx, monkeypatch)
        assert len(seen) == len(qd)
        lowest = math.inf
        for row, logl in zip(qd, seen):
            lowest = min(lowest, float(logl.min()))
            assert tuple(row) == (math.fsum(logl), float(logl.size), lowest)
