"""What is true of the host backend and not of the device one.

``test_backend`` holds the protocol, and runs every test in it against both
backends.  This file is the host's halo: the capabilities it declares, the
structures only it has, and the claims only it can make.

The batched place is the largest of those.  It must match the device place in
``gpu_archive``: reduce the candidates of one batch to one winner per niche,
compare that winner against the incumbent, and either count a new niche or
accumulate a gain.  The two are separate implementations of one rule, so each is
tested against the rule rather than against the other.

The rest is what unified memory buys.  The host holds one archive and writes it
in place, so the statistics it reports and the archive it finalizes are that
object rather than a copy of it.  A device can only promise an equal archive,
which is what the core suite asks of both.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.archive import Elite, EliteArchive
from hifuku.backend import Capabilities, RunContext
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
#
# That this backend satisfies the protocol is asserted in ``test_backend``,
# which runs the protocol suite over every backend.  What is left here is what
# only the host backend claims.

def test_the_host_declares_float32_likelihoods_and_float64_geometry():
    """The partials are float32 on both engines, and the host keeps float64
    branch lengths, so its residual is read at float64."""
    from hifuku.cpu_backend import CpuBackend

    assert dict(CpuBackend().caps.precision) == {
        "logL": "float32", "z": "float64", "edge_len": "float64"}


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


def test_the_stats_best_is_the_archive_it_holds(ctx):
    """The host reports from the archive object it is still writing.

    A device copies its statistics back and cannot be asked this, so the claim
    is host-only: the number ``read_stats`` gives is the maximum over the very
    elites the handle carries, rather than a snapshot that has drifted.
    """
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    backend.submit_batch(handle, backend.read_keys(handle, 0), 300,
                         float("-inf"))
    assert backend.read_stats(handle).best == pytest.approx(
        max(e.logL for e in handle.archive.elites.values()))


def test_finalize_hands_back_the_live_archive(ctx):
    """The host has one archive, so finalizing returns that object itself.

    A device builds an archive from what it copies back, and can only promise
    an equal one.  This identity is what host unified memory buys.
    """
    backend = CpuBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    assert backend.finalize(handle) is handle.archive


# ---- reading the elites -----------------------------------------------------

def _seeded_cpu(ctx):
    """Build, fit, prepare and seed a host backend for one short survey."""
    backend = CpuBackend()
    params = backend.fit(ctx, _params())
    handle = backend.prepare(ctx, params)
    backend.seed(handle)
    return backend, handle


def test_read_elites_matches_the_archive(ctx):
    backend, handle = _seeded_cpu(ctx)
    ij, logl = backend.read_elites(handle)
    archive = handle.archive
    assert [tuple(x) for x in ij] == sorted(archive.keys)
    assert list(logl) == [archive.elites[k].logL for k in sorted(archive.keys)]


# ---- walk structure --------------------------------------------------------
#
# These two sit here for a reason worth naming, because it is a gap in the
# protocol rather than a property of the host.
#
# ``n_walkers`` and ``walk_steps`` say that a pass draws one parent per walker
# and writes one candidate per step, so a pass produces ``n_walkers *
# walk_steps`` candidates.  That is a claim about every backend.  Only the host
# can be watched making them: ``CpuHandle`` carries an ``on_candidates`` hook
# and the protocol defines none, so the device's pass structure is visible only
# through the niches it happens to fill.
#
# Giving the protocol a way to observe candidates would move both tests into
# ``test_backend`` and let the device answer for the same claim.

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


# ---- the move tally ---------------------------------------------------------
#
# ``CpuBackend.read_stats(handle).moves`` must carry the same shape and the
# same meaning as the device's tally; see ``gpu_archive.tally_moves`` and
# ``test_gpu_backend.test_the_move_tally_accounts_for_every_proposal``.  The
# host's ``off_chart`` column is excluded here: the host archive has no chart
# boundary, so that column stays zero on this engine and is not comparable to
# the device's.

def test_the_host_tally_accounts_for_every_proposal(ctx):
    backend, handle = _seeded_cpu(ctx)
    backend.submit_batch(handle, None, 2 * handle.params.n_walkers, -np.inf)
    moves = backend.read_stats(handle).moves
    assert moves[:, 0].sum() == 2 * handle.params.n_walkers * handle.params.walk_steps
    assert moves[:, 1:7].sum() == moves[:, 0].sum()


def test_the_host_never_flags_a_proposal_off_chart(ctx):
    backend, handle = _seeded_cpu(ctx)
    backend.submit_batch(handle, None, 20 * handle.params.n_walkers, -np.inf)
    moves = backend.read_stats(handle).moves
    assert moves[:, 1].sum() == 0


def test_the_host_tally_gain_is_never_negative(ctx):
    backend, handle = _seeded_cpu(ctx)
    backend.submit_batch(handle, None, 20 * handle.params.n_walkers, -np.inf)
    moves = backend.read_stats(handle).moves
    assert (moves[:, 7] >= 0).all()


def test_the_host_tally_repeats_under_the_same_seed(ctx):
    def tally():
        backend, handle = _seeded_cpu(ctx)
        backend.submit_batch(handle, None, 20 * handle.params.n_walkers, -np.inf)
        return backend.read_stats(handle).moves

    assert np.array_equal(tally(), tally())


