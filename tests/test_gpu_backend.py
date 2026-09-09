"""What is true of the device backend and not of the host one.

``test_backend`` holds the protocol, and runs every test in it against both
backends.  This file is the device's halo: the capabilities it declares, and the
failure modes only a device can reach.

Two claims carry most of the weight.

``gate_window`` controls the halt on this engine, so a user who tunes it sees
the halt move.  Both engines then halt on one rule, the trailing window of
``gate_window`` checkpoints, which is what gives ``gate_window``,
``coverage_eps`` and ``precision_eps`` one meaning on either engine.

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
    """A small gene on a real device: the fit reaches the tuned ceiling."""
    from hifuku.constants import ARCHIVE_WALK_M
    from hifuku.params import ArchiveParams
    backend = _backend()
    fitted = backend.fit(ctx, ArchiveParams.resolve(backend.caps.defaults))
    assert not fitted.needs_fitting
    assert fitted.n_walkers == ARCHIVE_WALK_M


def test_the_fit_leaves_a_stated_count_alone(ctx):
    """Explicit is law: a count the caller named is not measured away."""
    from hifuku.params import ArchiveParams
    backend = _backend()
    stated = ArchiveParams.resolve(backend.caps.defaults, {"n_walkers": 7})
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


class _RecordingState:
    """A device state array that records which rows were asked for."""

    def __init__(self, rows):
        self._rows = np.asarray(rows, dtype=np.float32)
        self.asked = []

    def __getitem__(self, flat):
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
    from hifuku.gpu_backend import _each_state
    state = _RecordingState(np.arange(40 * 6, dtype=np.float32).reshape(40, 6))
    got = list(_each_state(state, [3, 17, 31]))
    assert [flat for flat, _row in got] == [3, 17, 31]
    assert state.asked == [3, 17, 31]
    assert "all" not in state.asked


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

def test_gate_window_changes_the_gpu_halt():
    """A wider window requires more quiet checkpoints, so the halt moves."""
    from hifuku.gpu_walk import run_archive_gpu
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    tri = AnchorTriangle.from_anchors(r1, r2, r3)

    def run(gate_window):
        return run_archive_gpu(
            r1, r2, r3, alns["A"], jc69(), [r1], tri, tt,
            cell=0.125, seed=0, n_iters=200_000, logl_margin=15.0,
            gate_window=gate_window)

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
    from hifuku.constants import ARCHIVE_GATE_WINDOW
    from hifuku.gpu_walk import run_archive_gpu
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    tri = AnchorTriangle.from_anchors(r1, r2, r3)
    res = run_archive_gpu(r1, r2, r3, alns["A"], jc69(), [r1], tri, tt,
                          cell=0.125, seed=0, n_iters=100_000, logl_margin=15.0)

    h = res.history
    n_filled = h[:, 1]
    cp_new = list(np.diff(n_filled))
    for row in range(1, h.shape[0]):
        want, _ = windowed_rates(cp_new[:row], [0.0] * row, 1.0,
                                 ARCHIVE_GATE_WINDOW, n_filled[row])
        got = h[row, 3]
        if np.isnan(want):
            assert np.isnan(got), row
        else:
            assert got == pytest.approx(want, rel=1e-9), row


def test_one_halt_rule_has_one_set_of_constants():
    """The halt reads gate_window and the two epsilons, and nothing else."""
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
