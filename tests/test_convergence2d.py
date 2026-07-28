"""Tests for the 2D map-fidelity convergence gate."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import pearsonr

from hifuku.convergence2d import (
    ConvergenceMonitor,
    map_fidelity,
    weighted_jaccard,
    weighted_pearson,
)


# ---------------------------------------------------------------------------
# TestWeightedPearson

class TestWeightedPearson:
    def test_matches_unweighted_at_uniform_weights(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=50)
        y = 0.7 * x + 0.3 * rng.normal(size=50)
        expected = pearsonr(x, y)[0]
        assert weighted_pearson(x, y, np.ones(50)) == pytest.approx(expected, abs=1e-9)

    def test_perfect_correlation(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        assert weighted_pearson(x, 2 * x + 5, np.ones(4)) == pytest.approx(1.0)

    def test_weighting_downweights_outlier(self):
        x = np.array([1.0, 2.0, 3.0, 10.0])
        y = np.array([1.0, 2.0, 3.0, -5.0])
        hi = weighted_pearson(x, y, np.array([1.0, 1.0, 1.0, 1e-6]))
        lo = weighted_pearson(x, y, np.ones(4))
        assert hi > lo

    def test_zero_variance_is_nan(self):
        assert np.isnan(weighted_pearson([1, 1, 1], [1, 2, 3], [1, 1, 1]))


# ---------------------------------------------------------------------------
# TestWeightedJaccard

class TestWeightedJaccard:
    def test_identical_is_one(self):
        a = np.array([1.0, 2.0, 3.0])
        assert weighted_jaccard(a, a) == pytest.approx(1.0)

    def test_disjoint_is_zero(self):
        assert weighted_jaccard([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]) == pytest.approx(0.0)

    def test_partial_overlap(self):
        # min = [1, 0] = 1, max = [2, 1] = 3.
        assert weighted_jaccard([2.0, 0.0], [1.0, 1.0]) == pytest.approx(1.0 / 3.0)

    def test_single_hit_negligible(self):
        a = np.array([100.0, 100.0, 1.0, 0.0])
        b = np.array([100.0, 100.0, 0.0, 1.0])
        assert weighted_jaccard(a, b) > 0.98


# ---------------------------------------------------------------------------
# TestConvergenceMonitor

class TestConvergenceMonitor:
    def test_needs_two_windows(self):
        mon = ConvergenceMonitor(window_rounds=2)
        rng = np.random.default_rng(0)
        for _ in range(3):        # fewer than 2 * window_rounds
            mon.add_round(rng.random(20), rng.random(20), rng.normal(size=20))
        conv, interior, footprint = mon.check()
        assert not conv
        assert np.isnan(interior)

    def test_identical_windows_converge(self):
        mon = ConvergenceMonitor(
            window_rounds=2, interior_thresh=0.9, footprint_thresh=0.9
        )
        rng = np.random.default_rng(1)
        lam1 = rng.random(300)
        lam2 = rng.random(300) * (1.0 - lam1)     # keep inside the chart
        logL = 5.0 * lam1 + 3.0 * lam2            # deterministic elevation
        for _ in range(4):
            mon.add_round(lam1, lam2, logL)
        conv, interior, footprint = mon.check()
        assert conv
        assert interior > 0.9
        assert footprint > 0.9

    def test_moving_coverage_does_not_converge(self):
        mon = ConvergenceMonitor(
            window_rounds=2, interior_thresh=0.9, footprint_thresh=0.9
        )
        rng = np.random.default_rng(2)
        for r in range(4):        # the sampled region drifts each round
            lam1 = np.clip(0.3 * rng.random(300) + 0.2 * r, 0.0, 1.0)
            lam2 = 0.2 * rng.random(300)
            mon.add_round(lam1, lam2, rng.normal(size=300))
        conv, _, footprint = mon.check()
        assert not conv
        assert footprint < 0.9


# ---------------------------------------------------------------------------
# TestMapFidelity

class TestMapFidelity:
    def _surface(self, lam1, lam2, logL, n_rounds, spc):
        return SimpleNamespace(
            lambda1=lam1, lambda2=lam2, logL=logL,
            n_rounds=n_rounds, steps_per_round=spc, n_chains=1,
        )

    def test_replay_converges_on_stable_surface(self):
        rng = np.random.default_rng(3)
        n_rounds, spc = 4, 300
        base1 = rng.random(spc)
        base2 = rng.random(spc) * (1.0 - base1)
        lam1 = np.tile(base1, n_rounds)
        lam2 = np.tile(base2, n_rounds)
        logL = 5.0 * lam1 + 3.0 * lam2
        surf = self._surface(lam1, lam2, logL, n_rounds, spc)
        out = map_fidelity(surf, window_rounds=2)
        assert out["converged"]
        assert out["interior"] > 0.9
        assert out["footprint"] > 0.9

    def test_replay_too_short_not_converged(self):
        rng = np.random.default_rng(4)
        surf = self._surface(rng.random(40), rng.random(40), rng.normal(size=40), 2, 20)
        out = map_fidelity(surf, window_rounds=2)   # needs 4 rounds
        assert not out["converged"]
