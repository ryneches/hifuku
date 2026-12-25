"""Tests for the elite-archive survey (MAP-Elites), Phase 0.

The survey runs on the committed synthetic dataset (8 taxa, 250 sites, three
genes).  The gate for Phase 0 is that the archive fills, coverage grows
monotonically, and the elite log-likelihood is a monotone ratchet that reaches a
plausible peak.  The spatial correlation with the v0.19.0 elevation map is
checked in the validation notebook, not here.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.archive import Elite, EliteArchive, locate_tree, run_archive
from hifuku.nj import nj_tree
from hifuku.pruning import log_likelihood
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402
from tests.scheduling import shared_object


@pytest.fixture(scope="module")
def synthetic_setup():
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt) for g in ("A", "B", "C")}
    anchors = {g: nj_tree(alns[g], tt) for g in ("A", "B", "C")}
    r1, r2, r3 = anchors["A"], anchors["B"], anchors["C"]
    # Pure branch length, so the recorded niche counts below describe one fixed
    # chart scale rather than whatever the default weight happens to be.
    triangle = AnchorTriangle.from_anchors(r1, r2, r3, w=0.0)
    return {"tt": tt, "alns": alns, "r1": r1, "r2": r2, "r3": r3, "triangle": triangle}


@pytest.fixture(scope="module")
def geneA_result(synthetic_setup):
    s = synthetic_setup
    return run_archive(
        r1=s["r1"], r2=s["r2"], r3=s["r3"],
        alignment=s["alns"]["A"], model=jc69(),
        start_trees=[s["r1"]],
        triangle=s["triangle"], taxon_table=s["tt"],
        cell=0.125, logl_margin=15.0, n_iters=8000, seed=0,
    )


# ---------------------------------------------------------------------------
# EliteArchive unit behavior

class TestEliteArchive:
    def test_niche_of_unbounded(self):
        a = EliteArchive(cell=0.1, origin=0.0)
        assert a.niche_of(0.05, 0.05) == (0, 0)
        assert a.niche_of(0.95, 0.95) == (9, 9)
        assert a.niche_of(-0.1, 0.5) == (-1, 5)     # negative indices allowed
        assert a.niche_of(1.55, 2.05) == (15, 20)   # no chart window

    def test_place_empty_then_better_only(self):
        a = EliteArchive(cell=0.25)
        t = object()
        assert a.place((1, 1), Elite(-100.0, t, 0.0)) is True   # empty
        assert a.n_filled == 1
        assert a.place((1, 1), Elite(-120.0, t, 0.0)) is False  # worse
        assert a.place((1, 1), Elite(-90.0, t, 0.0)) is True    # better
        assert a.elites[(1, 1)].logL == -90.0
        assert a.keys == [(1, 1)]                               # key added once

    def test_elevation_grid_shape_and_mask(self):
        a = EliteArchive(cell=0.25)
        a.place((0, 0), Elite(-10.0, object(), 0.0))
        a.place((3, 2), Elite(-5.0, object(), 0.0))
        g = a.elevation_grid()
        assert g.shape == (4, 3)                # filled bounding box (i 0..3, j 0..2)
        assert g.count() == 2
        assert g[0, 0] == -10.0 and g[3, 2] == -5.0


def _empty_archive() -> EliteArchive:
    return EliteArchive(cell=0.25)


def _elite(logL: float) -> Elite:
    return Elite(logL, object(), 0.0)


class TestPlaceBatchOutcomes:
    """``place_batch(..., outcomes=True)`` reports each candidate's fate."""

    def test_place_batch_reports_each_candidates_outcome(self):
        archive = _empty_archive()
        out = archive.place_batch(
            [((0, 0), _elite(-5.0)), ((0, 0), _elite(-4.0)),
             ((1, 1), _elite(-3.0))], outcomes=True)
        n_new, gain, outcomes = out
        assert outcomes == [(0, 0.0), (1, 0.0), (1, 0.0)]   # loser, two new niches
        assert (n_new, gain) == (2, 0.0)

    def test_outcome_code_two_reports_the_improvement(self):
        archive = _empty_archive()
        archive.place_batch([((0, 0), _elite(-10.0))])
        _, gain, outcomes = archive.place_batch(
            [((0, 0), _elite(-9.0)), ((0, 0), _elite(-4.0))], outcomes=True)
        assert outcomes == [(0, 0.0), (2, pytest.approx(6.0))]
        assert gain == pytest.approx(6.0)

    def test_without_outcomes_the_return_is_unchanged(self):
        archive = _empty_archive()
        out = archive.place_batch([((0, 0), _elite(-5.0))])
        assert out == (1, 0.0)


class TestAccessors:
    """Plotting/analysis accessors return plain arrays and dataframes."""

    _TRI = types.SimpleNamespace(
        P1=np.array([0.0, 0.0]), P2=np.array([2.0, 0.0]), P3=np.array([0.5, 1.5]))

    def _archive(self):
        a = EliteArchive(cell=0.1)
        a.place((1, 2), Elite(-100.0, object(), 0.1))
        a.place((5, 5), Elite(-90.0, object(), 0.0))
        a.place((7, 0), Elite(-110.0, object(), 0.3))
        return a

    def test_points_barycentric(self):
        x, y, logL, z = self._archive().points("barycentric")
        assert x.shape == y.shape == logL.shape == z.shape == (3,)
        assert set(np.round(logL).tolist()) == {-100.0, -90.0, -110.0}

    def test_points_cartesian_requires_anchors(self):
        with pytest.raises(ValueError):
            self._archive().points("cartesian")

    def test_points_cartesian_is_affine_image(self):
        from hifuku.utils import barycentric_to_cartesian
        a = self._archive()
        bx, by, _, _ = a.points("barycentric")
        cx, cy, _, _ = a.points("cartesian", anchors=self._TRI)
        ex, ey = barycentric_to_cartesian(bx, by, self._TRI)
        assert np.allclose(cx, ex) and np.allclose(cy, ey)

    def test_frame(self):
        import pandas as pd
        df = self._archive().frame(anchors=self._TRI)
        assert isinstance(df, pd.DataFrame)
        assert {"lam1", "lam2", "logL", "z", "x", "y"} <= set(df.columns)

    def test_records_barycentric(self):
        a = self._archive()
        r = a.records()
        assert r.shape == (3, 3)
        c1, c2, logL, _ = a.points("barycentric")
        assert np.allclose(r, np.column_stack([c1, c2, logL]))

    def test_records_cartesian(self):
        a = self._archive()
        r = a.records("cartesian", anchors=self._TRI)
        cx, cy, logL, _ = a.points("cartesian", anchors=self._TRI)
        assert np.allclose(r, np.column_stack([cx, cy, logL]))

    def test_stored_anchors_default(self):
        a = self._archive()
        a.anchors = self._TRI
        # cartesian accessors work with no anchors argument, using the stored ones
        xs, ys, _, _ = a.points("cartesian")
        ex, ey, _, _ = a.points("cartesian", anchors=self._TRI)
        assert np.allclose(xs, ex) and np.allclose(ys, ey)
        assert a.records("cartesian").shape == (3, 3)
        assert a.surface(n=20, coords="cartesian")[0].shape == (20, 20)
        assert {"x", "y"} <= set(a.frame().columns)

    def test_surface_barycentric(self):
        X, Y, Z = self._archive().surface(n=40)
        assert X.shape == Y.shape == Z.shape == (40, 40)
        u = Z.compressed()
        assert u.min() >= -110.0 - 1e-6 and u.max() <= -90.0 + 1e-6

    def test_surface_cartesian(self):
        X, Y, Z = self._archive().surface(n=40, coords="cartesian", anchors=self._TRI)
        assert X.shape == (40, 40) and Z.count() > 0

    def test_surface_empty_raises(self):
        with pytest.raises(ValueError):
            EliteArchive(cell=0.1).surface()


# ---------------------------------------------------------------------------
# The survey on synthetic data

class TestRunArchive:
    def test_dataset_present(self):
        for g in ("A", "B", "C"):
            assert (_SYNTH / f"gene{g}.fasta").exists()

    def test_archive_fills(self, geneA_result):
        """The survey occupies niches it was not given.

        One start tree is seeded, so an archive holding more than the one niche
        that tree lands in is an archive the walk moved out of.  How many more
        follows from this fixture's gate and chart scale and from the node
        numbering the walk draws its indices against, none of which this is
        about, so the count itself is not asserted.
        """
        arch = geneA_result.archive
        assert arch.n_filled > 1
        assert arch.n_filled == len(arch.keys)           # keys track elites

    def test_best_logL_finite(self, geneA_result):
        assert np.isfinite(geneA_result.archive.best_logL())

    def test_archive_carries_anchors(self, synthetic_setup, geneA_result):
        # The survey stores the triangle it was built against.
        assert geneA_result.archive.anchors is synthetic_setup["triangle"]

    def test_coverage_monotone(self, geneA_result):
        n_filled = geneA_result.history[:, 1]
        assert np.all(np.diff(n_filled) >= 0)            # coverage never shrinks

    def test_best_logL_monotone(self, geneA_result):
        best = geneA_result.history[:, 2]
        assert np.all(np.diff(best) >= -1e-9)            # the elite is a ratchet

    def test_elites_match_stored_trees(self, synthetic_setup, geneA_result):
        # Every stored elite's logL equals its tree's likelihood (no drift).
        s = synthetic_setup
        model = jc69()
        arch = geneA_result.archive
        for key in list(arch.elites)[:8]:
            e = arch.elites[key]
            assert abs(float(log_likelihood(e.tree, s["alns"]["A"], model)) - e.logL) < 1e-6

    def test_elite_beats_or_matches_seed_anchor(self, synthetic_setup, geneA_result):
        # The best elite should be at least as good as the seed anchor tree.
        s = synthetic_setup
        model = jc69()
        seed_logL = float(log_likelihood(s["r1"], s["alns"]["A"], model))
        assert geneA_result.archive.best_logL() >= seed_logL - 1e-6


class TestLogLGate:
    """The log-likelihood domain gate bounds exploration on a data-driven contour."""

    def _run(self, s, **kw):
        kw.setdefault("logl_margin", None)   # ungated baseline unless overridden
        return run_archive(
            r1=s["r1"], r2=s["r2"], r3=s["r3"], alignment=s["alns"]["A"], model=jc69(),
            start_trees=[s["r1"]], triangle=s["triangle"], taxon_table=s["tt"],
            cell=0.125, n_iters=8000, seed=0, halt=False, **kw,
        ).archive

    @pytest.fixture
    def ungated(self, synthetic_setup, tmp_path_factory):
        """The ungated baseline that both gate tests compare against.  It is
        surveyed once per suite run, and each test gets its own copy."""
        return shared_object(tmp_path_factory, "test_archive-ungated",
                             lambda: self._run(synthetic_setup, logl_margin=None))

    def test_margin_shrinks_domain_and_lifts_floor(self, synthetic_setup, ungated):
        s = synthetic_setup
        gated = self._run(s, logl_margin=30.0)
        assert gated.n_filled < ungated.n_filled
        ug = np.array([e.logL for e in ungated.elites.values()])
        gd = np.array([e.logL for e in gated.elites.values()])
        assert np.percentile(gd, 10) > np.percentile(ug, 10)

    def test_absolute_floor_bounds_walk_niches(self, synthetic_setup, ungated):
        s = synthetic_setup
        base = ungated
        floor = base.best_logL() - 30.0
        gated = self._run(s, logl_floor=floor)
        assert gated.n_filled < base.n_filled
        gd = np.array([e.logL for e in gated.elites.values()])
        # Only the ungated seed anchors may sit below the floor.
        assert int(np.sum(gd < floor - 1e-6)) <= 4

    def test_margin_and_floor_mutually_exclusive(self, synthetic_setup):
        s = synthetic_setup
        with pytest.raises(ValueError):
            run_archive(
                r1=s["r1"], r2=s["r2"], r3=s["r3"], alignment=s["alns"]["A"],
                model=jc69(), start_trees=[s["r1"]], triangle=s["triangle"],
                taxon_table=s["tt"], logl_margin=30.0, logl_floor=-5000.0,
            )


# ---------------------------------------------------------------------------
# Reliability: coherence, seed reproducibility, and z as an error channel

def _lag1_autocorr(grid) -> float:
    """Correlation of each filled niche with its right and lower neighbor."""
    g = grid.filled(np.nan)
    h, w = g.shape
    a, b = [], []
    for i in range(h):
        for j in range(w):
            if np.isnan(g[i, j]):
                continue
            if i + 1 < h and not np.isnan(g[i + 1, j]):
                a.append(g[i, j]); b.append(g[i + 1, j])
            if j + 1 < w and not np.isnan(g[i, j + 1]):
                a.append(g[i, j]); b.append(g[i, j + 1])
    return float(np.corrcoef(a, b)[0, 1])


@pytest.fixture
def repro_pair(synthetic_setup, tmp_path_factory):
    """Two archives of gene A from two seeds, surveyed once per suite run;
    each test gets its own copy."""
    s = synthetic_setup

    def build(seed):
        return run_archive(
            r1=s["r1"], r2=s["r2"], r3=s["r3"],
            alignment=s["alns"]["A"], model=jc69(),
            start_trees=[s["r1"]], triangle=s["triangle"], taxon_table=s["tt"],
            cell=0.125, logl_margin=None, n_iters=2500, seed=seed, halt=False,
        ).archive

    return shared_object(tmp_path_factory, "test_archive-repro_pair",
                         lambda: (build(0), build(1)))


@pytest.mark.survey_statistics
class TestArchiveReliability:
    """Statistical properties of the host survey surface, measured with
    correlation thresholds on real surveys of one gene."""

    def test_spatially_coherent(self, repro_pair):
        # Adjacent niches track each other, so the map is a real surface (~0.71).
        a0, _ = repro_pair
        assert _lag1_autocorr(a0.elevation_grid()) > 0.4

    def test_seed_reproducible(self, repro_pair):
        # The elite surface reproduces across seeds (~0.82).
        a0, a1 = repro_pair
        keys = [k for k in a0.elites if k in a1.elites]
        assert len(keys) >= 20
        e0 = np.array([a0.elites[k].logL for k in keys])
        e1 = np.array([a1.elites[k].logL for k in keys])
        assert float(np.corrcoef(e0, e1)[0, 1]) > 0.5

    def test_repro_error_tracks_z(self, repro_pair):
        # Seed disagreement is larger where the 2D chart is lossy (~0.65).
        a0, a1 = repro_pair
        keys = [k for k in a0.elites if k in a1.elites]
        err = np.array([abs(a0.elites[k].logL - a1.elites[k].logL) for k in keys])
        z = np.array([0.5 * (a0.elites[k].z + a1.elites[k].z) for k in keys])
        assert float(np.corrcoef(err, z)[0, 1]) > 0.2


# ---------------------------------------------------------------------------
# Auto-halt on discovery saturation

@pytest.fixture
def halted_result(synthetic_setup, tmp_path_factory):
    """A survey of gene A that halts on discovery saturation, surveyed once
    per suite run; each test gets its own copy."""
    s = synthetic_setup
    return shared_object(tmp_path_factory, "test_archive-halted_result", lambda: run_archive(
        r1=s["r1"], r2=s["r2"], r3=s["r3"],
        alignment=s["alns"]["A"], model=jc69(),
        start_trees=[s["r1"]], triangle=s["triangle"], taxon_table=s["tt"],
        cell=0.125, logl_margin=15.0, seed=0, halt_rule="rate",
    ))


@pytest.mark.survey_statistics
class TestArchiveConvergence:
    """The rate halt rule with the shipped thresholds, on a real host survey
    of up to 60 000 variations.  ``test_driver.py`` tests the halt decision,
    ``force_full_run`` and the short-budget warning on scripted streams.
    These tests calibrate the rule on one data set."""

    def test_auto_halts_before_budget(self, halted_result):
        r = halted_result
        assert r.halted is True
        assert 0 < r.halt_iter < 60000

    def test_halt_rates_below_thresholds(self, halted_result):
        from hifuku.constants import (HALT_RATE_COVERAGE_EPS,
                                      HALT_RATE_PRECISION_EPS)
        cov, prec = halted_result.history[-1, 3], halted_result.history[-1, 4]
        assert cov <= HALT_RATE_COVERAGE_EPS
        assert prec <= HALT_RATE_PRECISION_EPS

    def test_deficits_decline(self, halted_result):
        # The windowed rates at the halt are below their first finite values.
        h = halted_result.history
        finite = h[np.isfinite(h[:, 4])]
        assert len(finite) >= 2
        assert finite[-1, 3] <= finite[0, 3]     # coverage rate fell (or held at ~0)
        assert finite[-1, 4] < finite[0, 4]      # precision rate fell

    def test_force_full_run_disables_halt(self, synthetic_setup):
        s = synthetic_setup
        r = run_archive(
            r1=s["r1"], r2=s["r2"], r3=s["r3"],
            alignment=s["alns"]["A"], model=jc69(),
            start_trees=[s["r1"]], triangle=s["triangle"], taxon_table=s["tt"],
            cell=0.125, logl_margin=15.0, n_iters=6000, seed=0, force_full_run=True,
        )
        assert r.halted is False
        assert r.halt_iter == -1
        assert int(r.history[-1, 0]) == 6000

    def test_short_budget_not_halted(self, synthetic_setup):
        """A budget below the rate window cannot halt, and says so."""
        s = synthetic_setup
        with pytest.warns(RuntimeWarning, match="rate_window"):
            r = run_archive(
                r1=s["r1"], r2=s["r2"], r3=s["r3"],
                alignment=s["alns"]["A"], model=jc69(),
                start_trees=[s["r1"]], triangle=s["triangle"],
                taxon_table=s["tt"], cell=0.125, logl_margin=15.0,
                n_iters=2000, seed=0,   # 4 checkpoints, below the rate window
                halt_rule="rate",
            )
        assert r.halted is False


class TestLocate:
    def test_anchor_maps_to_its_vertex_barycentric(self, synthetic_setup):
        s = synthetic_setup
        tri, tt = s["triangle"], s["tt"]
        for tree, (e1, e2) in [(s["r1"], (1.0, 0.0)),
                               (s["r2"], (0.0, 1.0)),
                               (s["r3"], (0.0, 0.0))]:
            lam1, lam2, z = locate_tree(tree, tt, tri)
            assert lam1 == pytest.approx(e1, abs=1e-6)
            assert lam2 == pytest.approx(e2, abs=1e-6)
            assert z == pytest.approx(0.0, abs=1e-6)

    def test_anchor_maps_to_its_vertex_cartesian(self, synthetic_setup):
        s = synthetic_setup
        tri, tt = s["triangle"], s["tt"]
        for tree, P in [(s["r1"], tri.P1), (s["r2"], tri.P2), (s["r3"], tri.P3)]:
            x, y, _z = locate_tree(tree, tt, tri, coords="cartesian")
            assert (x, y) == pytest.approx((float(P[0]), float(P[1])), abs=1e-6)

    def test_invalid_coords_raises(self, synthetic_setup):
        s = synthetic_setup
        with pytest.raises(ValueError):
            locate_tree(s["r1"], s["tt"], s["triangle"], coords="polar")

    def test_standalone_locate_needs_no_preset_indices(self, synthetic_setup):
        # A fresh anchor tree has no global_leaf_indices; locate_tree sets them.
        s = synthetic_setup
        r2 = s["r2"]
        r2.global_leaf_indices = None
        lam1, lam2, _z = locate_tree(r2, s["tt"], s["triangle"])
        assert (lam1, lam2) == pytest.approx((0.0, 1.0), abs=1e-6)

    def test_survey_stores_taxon_table_and_metric(self, synthetic_setup, geneA_result):
        arch = geneA_result.archive
        assert arch.taxon_table is synthetic_setup["tt"]
        assert arch.metric is not None

    def test_archive_locate_matches_util(self, synthetic_setup, geneA_result):
        s = synthetic_setup
        got = geneA_result.archive.locate(s["r2"], coords="cartesian")
        ref = locate_tree(s["r2"], s["tt"], s["triangle"], coords="cartesian")
        assert got == pytest.approx(ref)

    def test_locate_without_context_raises(self, synthetic_setup):
        with pytest.raises(ValueError):
            EliteArchive().locate(synthetic_setup["r1"])


class TestTheMoveFrequenciesDecideWhatAWalkStepDoes:
    """The stated mix is the mix the walk takes, not a default behind it.

    Each move changes exactly one of the two things a tree carries. A
    prune-regraft and an interchange rewrite the topology. A slide and a scale
    rewrite branch lengths. ``split_lengths`` separates the two: its keys are
    the topology and its values are the lengths. A mix of one move therefore
    says which half of the tree may change, and the other half must not.
    """

    def _walk(self, tree, tt, mix, n=60, seed=0):
        """Trees from repeated variation under one move mix."""
        from hifuku.archive import _set_global_leaf_indices, _vary
        from hifuku.params import ArchiveParams

        params = ArchiveParams(**mix)
        rng = np.random.default_rng(seed)
        out, current = [], tree
        while len(out) < n:
            child, _kind = _vary(current, tt, rng, 0.05, 0.2, params.move_thresholds)
            if child is None:
                continue
            _set_global_leaf_indices(child, tt)
            out.append(child)
            current = child
        return out

    _ALL_NNI = dict(p_move_spr=0.0, p_move_nni=1.0,
                    p_move_slide=0.0, p_move_scale=0.0)
    _ALL_SLIDE = dict(p_move_spr=0.0, p_move_nni=0.0,
                      p_move_slide=1.0, p_move_scale=0.0)
    _ALL_SPR = dict(p_move_spr=1.0, p_move_nni=0.0,
                    p_move_slide=0.0, p_move_scale=0.0)

    def test_only_branch_moves_leave_the_topology_alone(self, synthetic_setup):
        """A walk of slides never leaves the seed's topology."""
        s = synthetic_setup
        seed_splits = set(s["r1"].split_lengths())
        for tree in self._walk(s["r1"], s["tt"], self._ALL_SLIDE):
            assert set(tree.split_lengths()) == seed_splits

    @staticmethod
    def _edge_lengths(tree):
        """The tree's branch lengths as a sorted multiset.

        The root carries no parent edge and holds NaN, which is dropped. The
        splits the lengths attach to are not compared here, because a
        topological move is meant to change those: what it must not change is
        the lengths themselves.

        Read from the edge array rather than from ``split_lengths``, whose two
        root-child edges share one key and are summed. An interchange next to
        the root moves an edge across that pair and changes the sum, without
        changing any branch length.
        """
        lengths = np.asarray(tree.edge_len, dtype=float)
        return np.sort(lengths[np.isfinite(lengths)])

    def test_only_topological_moves_leave_the_lengths_alone(self, synthetic_setup):
        """An interchange rewrites no edge, so the lengths are a fixed multiset."""
        s = synthetic_setup
        seed_lengths = self._edge_lengths(s["r1"])
        for tree in self._walk(s["r1"], s["tt"], self._ALL_NNI):
            assert np.array_equal(self._edge_lengths(tree), seed_lengths)

    def test_a_walk_of_interchanges_does_reach_new_topologies(self, synthetic_setup):
        """The guard above would also pass if no move were ever taken."""
        s = synthetic_setup
        seed_splits = set(s["r1"].split_lengths())
        walked = self._walk(s["r1"], s["tt"], self._ALL_NNI)
        assert any(set(t.split_lengths()) != seed_splits for t in walked)

    def test_a_walk_of_slides_does_change_the_lengths(self, synthetic_setup):
        """The same, for the other half of the tree."""
        s = synthetic_setup
        seed_lengths = self._edge_lengths(s["r1"])
        walked = self._walk(s["r1"], s["tt"], self._ALL_SLIDE)
        assert any(not np.array_equal(self._edge_lengths(t), seed_lengths)
                   for t in walked)

    def test_prune_regraft_also_leaves_the_topology_free(self, synthetic_setup):
        """The other topological move reaches topologies an interchange cannot."""
        s = synthetic_setup
        seed_splits = set(s["r1"].split_lengths())
        walked = self._walk(s["r1"], s["tt"], self._ALL_SPR)
        assert any(set(t.split_lengths()) != seed_splits for t in walked)

    def test_two_mixes_walk_to_different_places(self, synthetic_setup):
        """One RNG stream, two mixes: the mix is what makes the walks differ."""
        s = synthetic_setup
        slides = self._walk(s["r1"], s["tt"], self._ALL_SLIDE, seed=7)
        nnis = self._walk(s["r1"], s["tt"], self._ALL_NNI, seed=7)
        assert (set(slides[-1].split_lengths())
                != set(nnis[-1].split_lengths()))
