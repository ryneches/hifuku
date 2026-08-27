"""Tests for the batched place and the CPU backend.

The batched place must match the device place in ``gpu_archive``.  That routine
reduces the candidates of one batch to one winner per niche, compares the winner
against the incumbent, and counts a new niche or accumulates a gain.  The two
implementations must agree, because the CPU survey is the parity oracle for the
GPU survey.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.archive import Elite, EliteArchive
from hifuku.backend import Backend, Capabilities, RunContext, Stats
from hifuku.cpu_backend import CpuBackend
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"


@pytest.fixture(scope="module")
def setup():
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    anchors = {g: nj_tree(alns[g], tt) for g in ("A", "B", "C")}
    r1, r2, r3 = anchors["A"], anchors["B"], anchors["C"]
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
    base = dict(cell=0.125, n_iters=2000, seed=0, n_walkers=1, walk_steps=1,
                checkpoint_every=500, logl_margin=15.0)
    base.update(kw)
    return ArchiveParams(**base)


# ---- batched place ---------------------------------------------------------

def test_place_batch_keeps_the_best_candidate_for_a_niche():
    a = EliteArchive(cell=1.0)
    a.place_batch([((0, 0), Elite(-10.0, None, 0.0)),
                   ((0, 0), Elite(-5.0, None, 0.0)),
                   ((0, 0), Elite(-8.0, None, 0.0))])
    assert a.elites[(0, 0)].logL == -5.0
    assert a.n_filled == 1


def test_place_batch_counts_each_new_niche_once():
    a = EliteArchive(cell=1.0)
    n_new, gain = a.place_batch([((0, 0), Elite(-10.0, None, 0.0)),
                                 ((0, 0), Elite(-5.0, None, 0.0)),
                                 ((1, 1), Elite(-7.0, None, 0.0))])
    assert n_new == 2
    assert gain == 0.0


def test_a_new_niche_contributes_no_gain():
    """The device kernel accumulates a gain only over an incumbent."""
    a = EliteArchive(cell=1.0)
    _, gain = a.place_batch([((0, 0), Elite(-10.0, None, 0.0))])
    assert gain == 0.0


def test_gain_is_measured_against_the_incumbent():
    a = EliteArchive(cell=1.0)
    a.place_batch([((0, 0), Elite(-10.0, None, 0.0))])
    n_new, gain = a.place_batch([((0, 0), Elite(-4.0, None, 0.0))])
    assert n_new == 0
    assert gain == pytest.approx(6.0)


def test_gain_counts_the_batch_winner_only_once():
    """Two candidates beat the incumbent.  Only the winner's gain counts."""
    a = EliteArchive(cell=1.0)
    a.place_batch([((0, 0), Elite(-10.0, None, 0.0))])
    _, gain = a.place_batch([((0, 0), Elite(-6.0, None, 0.0)),
                             ((0, 0), Elite(-4.0, None, 0.0))])
    assert gain == pytest.approx(6.0)


def test_an_equal_candidate_does_not_replace_the_incumbent():
    """The device packs the incumbent with the maximum slot, so it wins ties."""
    a = EliteArchive(cell=1.0)
    keep = Elite(-10.0, None, 0.5)
    a.place_batch([((0, 0), keep)])
    n_new, gain = a.place_batch([((0, 0), Elite(-10.0, None, 0.9))])
    assert a.elites[(0, 0)] is keep
    assert (n_new, gain) == (0, 0.0)


def test_a_later_candidate_wins_an_exact_tie_within_one_batch():
    """The device packs the slot index low, so the higher index wins."""
    a = EliteArchive(cell=1.0)
    last = Elite(-10.0, None, 0.9)
    a.place_batch([((0, 0), Elite(-10.0, None, 0.1)), ((0, 0), last)])
    assert a.elites[(0, 0)] is last


def test_a_losing_candidate_leaves_the_incumbent_alone():
    a = EliteArchive(cell=1.0)
    a.place_batch([((0, 0), Elite(-4.0, None, 0.0))])
    n_new, gain = a.place_batch([((0, 0), Elite(-9.0, None, 0.0))])
    assert a.elites[(0, 0)].logL == -4.0
    assert (n_new, gain) == (0, 0.0)


def test_place_batch_appends_new_keys_in_order():
    a = EliteArchive(cell=1.0)
    a.place_batch([((2, 2), Elite(-1.0, None, 0.0)),
                   ((0, 0), Elite(-2.0, None, 0.0))])
    assert a.keys == [(2, 2), (0, 0)]


def test_an_empty_batch_changes_nothing():
    a = EliteArchive(cell=1.0)
    a.place_batch([((0, 0), Elite(-1.0, None, 0.0))])
    assert a.place_batch([]) == (0, 0.0)
    assert a.n_filled == 1


def test_place_batch_of_one_matches_place():
    """Single-walker mode must reproduce the sequential archive exactly."""
    batched, single = EliteArchive(cell=1.0), EliteArchive(cell=1.0)
    for key, logL in [((0, 0), -9.0), ((0, 0), -3.0), ((1, 0), -7.0),
                      ((0, 0), -5.0), ((1, 0), -7.0)]:
        batched.place_batch([(key, Elite(logL, None, 0.0))])
        single.place(key, Elite(logL, None, 0.0))
    assert {k: e.logL for k, e in batched.elites.items()} == \
           {k: e.logL for k, e in single.elites.items()}
    assert batched.keys == single.keys


# ---- backend protocol ------------------------------------------------------

def test_cpu_backend_satisfies_the_protocol():
    assert isinstance(CpuBackend(), Backend)


def test_cpu_capabilities_describe_a_host_backend():
    caps = CpuBackend().caps
    assert isinstance(caps, Capabilities)
    assert caps.name == "cpu"
    assert caps.unified_memory is True
    assert caps.can_read_trees is True


def test_cpu_defaults_ask_for_one_walker():
    """A CPU run defaults to one parent and one move per pass."""
    defaults = CpuBackend().caps.defaults
    assert defaults["n_walkers"] == 1
    assert defaults["walk_steps"] == 1


def test_seed_places_the_anchors_and_the_start_trees(ctx):
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    stats = backend.read_stats(handle)
    assert stats.n_keys >= 1
    assert np.isfinite(stats.best)


def test_prepare_does_no_survey_work(ctx):
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    assert backend.read_stats(handle).n_keys == 0


def test_submit_batch_runs_the_requested_number_of_variations(ctx):
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    before = backend.read_stats(handle)
    keys = backend.read_keys(handle, 0)
    backend.submit_batch(handle, keys, 200, float("-inf"))
    after = backend.read_stats(handle)
    assert after.n_keys > before.n_keys


def test_read_keys_returns_only_the_new_entries(ctx):
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    first = backend.read_keys(handle, 0)
    backend.submit_batch(handle, first, 200, float("-inf"))
    since = backend.read_keys(handle, first.size)
    assert since.size == backend.read_stats(handle).n_keys - first.size


def test_read_stats_reports_the_elite_range(ctx):
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    backend.submit_batch(handle, backend.read_keys(handle, 0), 300,
                         float("-inf"))
    stats = backend.read_stats(handle)
    assert isinstance(stats, Stats)
    assert stats.elite_range >= 0.0
    assert stats.best == pytest.approx(
        max(e.logL for e in handle.archive.elites.values()))


def test_read_map_is_nan_where_unoccupied(ctx):
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    backend.submit_batch(handle, backend.read_keys(handle, 0), 300,
                         float("-inf"))
    grid = backend.read_map(handle)
    assert grid.ndim == 2
    assert np.isnan(grid).any() or np.isfinite(grid).all()
    assert np.nanmax(grid) == pytest.approx(backend.read_stats(handle).best)


def test_read_trees_is_a_snapshot_that_later_work_does_not_change(ctx):
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    snapshot = backend.read_trees(handle)
    n_before = len(snapshot)
    backend.submit_batch(handle, backend.read_keys(handle, 0), 300,
                         float("-inf"))
    assert len(snapshot) == n_before
    assert len(backend.read_trees(handle)) > n_before


def test_the_floor_stops_a_candidate_from_making_a_niche(ctx):
    """A floor above every reachable tree admits nothing new."""
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    before = backend.read_stats(handle).n_keys
    backend.submit_batch(handle, backend.read_keys(handle, 0), 300, 1.0e9)
    assert backend.read_stats(handle).n_keys == before


def test_finalize_returns_the_archive(ctx):
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    assert backend.finalize(handle) is handle.archive


# ---- walk structure --------------------------------------------------------

def test_a_walk_step_of_two_makes_two_candidates_per_walker(ctx):
    """Each move of an unconditional walk writes one candidate."""
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params(n_walkers=3, walk_steps=2))
    backend.seed(handle)
    seen = []
    handle.on_candidates = seen.append
    backend.submit_batch(handle, backend.read_keys(handle, 0), 6,
                         float("-inf"))
    assert [len(batch) for batch in seen] == [6]


def test_a_pass_draws_one_parent_per_walker(ctx):
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params(n_walkers=4, walk_steps=1))
    backend.seed(handle)
    seen = []
    handle.on_candidates = seen.append
    backend.submit_batch(handle, backend.read_keys(handle, 0), 12,
                         float("-inf"))
    assert [len(batch) for batch in seen] == [4, 4, 4]


def test_the_same_seed_gives_the_same_archive(ctx):
    def run():
        backend = CpuBackend()
        handle = backend.prepare(ctx, _params())
        backend.seed(handle)
        backend.submit_batch(handle, backend.read_keys(handle, 0), 400,
                             float("-inf"))
        return sorted((k, round(e.logL, 9))
                      for k, e in handle.archive.elites.items())

    assert run() == run()
