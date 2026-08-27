"""Tests for the CUDA backend behind the driver protocol.

Two requirements carry the weight here, and the plan calls them F3 and F4.

F3.  ``gate_window`` controls the halt on this engine.  A user who tunes it sees
the halt move.

F4.  Both engines halt on one rule: the trailing window of ``gate_window``
checkpoints.  ``gate_window``, ``coverage_eps`` and ``precision_eps`` therefore
carry one meaning on either engine, which is what makes the CPU survey a usable
parity oracle for this one.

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
from hifuku.backend import Backend, Capabilities, RunContext, Stats
from hifuku.driver import windowed_rates
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams, GpuParams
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

def test_cuda_backend_satisfies_the_protocol():
    assert isinstance(_backend(), Backend)


def test_cuda_capabilities_name_the_device():
    caps = _backend().caps
    assert isinstance(caps, Capabilities)
    assert caps.name == "numba-cuda"
    assert caps.can_read_trees is True
    assert isinstance(caps.unified_memory, bool)


def test_cuda_defaults_ask_for_many_walkers():
    from hifuku.constants import ARCHIVE_WALK_K, ARCHIVE_WALK_M
    defaults = _backend().caps.defaults
    assert defaults["n_walkers"] == ARCHIVE_WALK_M
    assert defaults["walk_steps"] == ARCHIVE_WALK_K


def test_the_default_cadence_is_eight_passes_per_checkpoint():
    """4096 variations over 512 walkers gives eight passes between checkpoints."""
    from hifuku.params import ArchiveParams
    p = ArchiveParams.resolve(_backend().caps.defaults)
    assert p.passes_per_checkpoint == 8


def test_prepare_does_no_survey_work(ctx):
    b = _backend()
    h = b.prepare(ctx, _params())
    assert b.read_stats(h).n_keys == 0


def test_seed_places_the_anchors(ctx):
    b = _backend()
    h = b.prepare(ctx, _params())
    b.seed(h)
    b.sync()
    stats = b.read_stats(h)
    assert stats.n_keys >= 1
    assert np.isfinite(stats.best)


def test_submit_batch_fills_niches(ctx):
    b = _backend()
    h = b.prepare(ctx, _params())
    b.seed(h)
    b.sync()
    before = b.read_stats(h).n_keys
    b.submit_batch(h, b.read_keys(h, 0), 512, float("-inf"))
    b.sync()
    assert b.read_stats(h).n_keys > before


def test_read_keys_returns_only_the_new_entries(ctx):
    b = _backend()
    h = b.prepare(ctx, _params())
    b.seed(h)
    b.sync()
    first = b.read_keys(h, 0)
    n_first = b.read_stats(h).n_keys
    b.submit_batch(h, first, 512, float("-inf"))
    b.sync()
    fresh = b.read_keys(h, n_first)
    assert fresh.size <= b.read_stats(h).n_keys - n_first
    assert not np.intersect1d(fresh, first).size


def test_read_stats_reports_a_non_negative_elite_range(ctx):
    b = _backend()
    h = b.prepare(ctx, _params())
    b.seed(h)
    b.submit_batch(h, b.read_keys(h, 0), 512, float("-inf"))
    b.sync()
    stats = b.read_stats(h)
    assert isinstance(stats, Stats)
    assert stats.elite_range >= 0.0
    assert stats.gain >= 0.0


def test_read_map_is_nan_where_unoccupied(ctx):
    b = _backend()
    h = b.prepare(ctx, _params())
    b.seed(h)
    b.submit_batch(h, b.read_keys(h, 0), 512, float("-inf"))
    b.sync()
    grid = b.read_map(h)
    assert grid.ndim == 2
    assert np.isnan(grid).any()
    assert np.nanmax(grid) == pytest.approx(b.read_stats(h).best, abs=1e-3)


def test_read_trees_returns_one_tree_per_occupied_niche(ctx):
    b = _backend()
    h = b.prepare(ctx, _params())
    b.seed(h)
    b.submit_batch(h, b.read_keys(h, 0), 512, float("-inf"))
    b.sync()
    trees = b.read_trees(h)
    assert len(trees) == b.read_stats(h).n_keys
    a_key = next(iter(trees))
    assert isinstance(a_key, tuple) and len(a_key) == 2
    assert trees[a_key].n_leaves == ctx.taxon_table.__len__()


def test_finalize_returns_a_populated_archive(ctx):
    from hifuku.archive import EliteArchive
    b = _backend()
    h = b.prepare(ctx, _params())
    b.seed(h)
    b.submit_batch(h, b.read_keys(h, 0), 512, float("-inf"))
    b.sync()
    archive = b.finalize(h)
    assert isinstance(archive, EliteArchive)
    assert archive.n_filled == b.read_stats(h).n_keys


def test_submit_batch_does_not_synchronize(ctx, monkeypatch):
    """The driver queues the next chunk before the monitor runs.

    A synchronizing submit would give that ordering away and idle the device.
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


# ---- F3: gate_window is live ----------------------------------------------

def test_gate_window_changes_the_gpu_halt():
    """F3.  A wider window requires more quiet checkpoints, so the halt moves."""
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


# ---- F4: one halt rule -----------------------------------------------------

def test_the_gpu_history_holds_windowed_rates():
    """F4.  The coverage column holds the trailing-window rate.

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
    """F4.  The halt reads gate_window and the two epsilons, and nothing else."""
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
