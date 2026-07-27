"""
Tests for analysis2d.bias_frames and analysis2d.reweighted_coverage.

All tests use synthetic LikelihoodSurface objects; no real data or GPU needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from hifuku.analysis2d import reweighted_coverage, bias_frames
from hifuku.constants import DEFAULT_MOVIE_N_GRID


# ---------------------------------------------------------------------------
# Synthetic surface factory

def _fake_surface(
    n_rounds: int = 8,
    n_max: int = 16,
    n_chains: int = 2,
    steps_per_round: int = 5,
    kT: float = 1.0,
    delta_T: float = 4.0,
    seed: int = 0,
    deposit_weight: float = 1.0,
    use_surface_vnow: bool = False,
) -> object:
    """
    Build a LikelihoodSurface with known, controlled bias deposits.

    All particles start at the centroid (1/3, 1/3) with zero weight.  Then
    `n_rounds` rounds of deposits are applied, each adding a small positive
    weight to the centroid particle so the bias is concentrated there.

    The MCMC samples are drawn uniformly from the full [0,1]x[0,1] grid
    (not restricted to the anchor triangle) to reflect that chains may
    project to any point in the barycentric plane.
    """
    from hifuku.kernel_particle import KernelParticleSurface
    from hifuku.surface import LikelihoodSurface

    rng = np.random.default_rng(seed)
    h = 0.25

    # All particles at the centroid
    centroid = np.array([1.0 / 3.0, 1.0 / 3.0])
    positions = np.tile(centroid, (n_max, 1))

    # Build snapshots: one per round + initial (all-zero weights)
    snap_pos = np.empty((n_rounds + 1, n_max, 2), dtype=np.float64)
    snap_wgt = np.zeros((n_rounds + 1, n_max), dtype=np.float64)

    for r in range(n_rounds + 1):
        snap_pos[r] = positions
        # Ramp up weight linearly so later rounds have higher bias
        snap_wgt[r, 0] = deposit_weight * r

    # Samples drawn uniformly from the full barycentric plane
    n_samples = n_chains * n_rounds * steps_per_round
    pts = rng.uniform(0.0, 1.0, (n_samples, 2))
    lam1 = pts[:, 0]
    lam2 = pts[:, 1]

    # use_surface_vnow=True gives TP weights correlated with the bias surface
    # (needed for coincidence tests).  The default uses random v_now so that
    # TP weights don't collapse to a single sample (which makes gaussian_kde
    # fail with a singular covariance matrix on small synthetic datasets).
    if use_surface_vnow:
        from hifuku.kernel_particle import KernelParticleSurface as _KPS
        kps_eval = _KPS(snap_pos[-1], h)
        kps_eval._weights[:] = snap_wgt[-1]
        v_now_raw = kps_eval.evaluate_batch(np.stack([lam1, lam2], axis=1))
        v_now = np.clip(v_now_raw, 0.0, 10.0)   # cap to avoid overflow in exp
    else:
        v_now = rng.uniform(0.0, max(deposit_weight, 1e-3), n_samples)

    accepted = rng.integers(0, 2, size=n_samples, dtype=bool)
    chain_id = np.repeat(np.arange(n_chains, dtype=np.int32),
                         n_rounds * steps_per_round)

    return LikelihoodSurface(
        lambda1=lam1,
        lambda2=lam2,
        z_residual=np.zeros(n_samples),
        v_now=v_now,
        logL=rng.uniform(-200.0, -100.0, n_samples),
        accepted=accepted,
        chain_id=chain_id,
        bias_round_positions=snap_pos,
        bias_round_weights=snap_wgt,
        h=h,
        n_chains=n_chains,
        n_rounds=n_rounds,
        steps_per_round=steps_per_round,
        seed=seed,
        kT=kT,
        delta_T=delta_T,
    )


# ---------------------------------------------------------------------------
# TestMovieFrames

class TestMovieFrames:
    def test_shape_default_grid(self):
        surf = _fake_surface(n_rounds=4, n_max=16)
        frames = bias_frames(surf)
        assert frames.shape == (5, DEFAULT_MOVIE_N_GRID, DEFAULT_MOVIE_N_GRID)

    def test_shape_custom_grid(self):
        surf = _fake_surface(n_rounds=6)
        frames = bias_frames(surf, n_grid=32)
        assert frames.shape == (7, 32, 32)

    def test_n_rounds_plus_one_frames(self):
        for n in (2, 5, 10):
            surf = _fake_surface(n_rounds=n)
            frames = bias_frames(surf, n_grid=16)
            assert frames.shape[0] == n + 1

    def test_grid_shape_consistent_across_rounds(self):
        surf = _fake_surface(n_rounds=4)
        frames = bias_frames(surf, n_grid=20)
        for r in range(5):
            assert frames[r].shape == (20, 20)

    def test_zero_support_region_masked(self):
        # Particles are all at the centroid with h=0.25; the far corner (1,1)
        # is at distance ~0.94 >> h from the centroid, so V==0 there.
        surf = _fake_surface(n_rounds=2, deposit_weight=1.0)
        frames = bias_frames(surf, n_grid=16)
        assert frames.mask[-1, -1, -1], "far corner should be masked (no kernel support)"

    def test_outside_anchor_triangle_not_masked_by_geometry(self):
        # Geometry alone must not mask; only V==0 (no bias coverage) does.
        # Place a particle outside the anchor triangle so V>0 there.
        from hifuku.analysis2d import _data_bounds
        from hifuku.surface import LikelihoodSurface
        n_max, n_rounds, h = 4, 2, 0.4
        # Particle at (-0.1, 0.2): outside the standard anchor triangle
        pos = np.array([[-0.1, 0.2]] * n_max, dtype=np.float64)
        snap_pos = np.tile(pos, (n_rounds + 1, 1, 1))
        snap_wgt = np.zeros((n_rounds + 1, n_max), dtype=np.float64)
        snap_wgt[1:, 0] = 1.0   # nonzero weight in later rounds
        rng = np.random.default_rng(0)
        n_s = 20
        pts = rng.uniform(-0.2, 0.5, (n_s, 2))
        surf = LikelihoodSurface(
            lambda1=pts[:, 0], lambda2=pts[:, 1],
            z_residual=np.zeros(n_s), v_now=np.zeros(n_s),
            logL=np.full(n_s, -10.0), accepted=np.ones(n_s, dtype=bool),
            chain_id=np.zeros(n_s, dtype=np.int32),
            bias_round_positions=snap_pos, bias_round_weights=snap_wgt,
            h=h, n_chains=1, n_rounds=n_rounds, steps_per_round=n_s,
            seed=0, kT=1.0, delta_T=4.0,
        )
        n_grid = 20
        frames = bias_frames(surf, n_grid=n_grid)
        # Find grid index closest to the particle position using the same
        # data-driven bounds that bias_frames computes.
        all_pos = snap_pos.reshape(-1, 2)
        l1min, l1max, l2min, l2max = _data_bounds(all_pos, margin=h)
        lam1_ax = np.linspace(l1min, l1max, n_grid)
        lam2_ax = np.linspace(l2min, l2max, n_grid)
        idx1 = int(np.argmin(np.abs(lam1_ax - (-0.1))))
        idx2 = int(np.argmin(np.abs(lam2_ax - 0.2)))
        assert not frames.mask[-1, idx1, idx2], \
            "point outside anchor triangle with V>0 should NOT be masked by geometry"

    def test_zero_support_masked_in_round0(self):
        # Round 0 has all-zero weights; V == 0 everywhere; all cells masked
        surf = _fake_surface(n_rounds=4, deposit_weight=1.0)
        frames = bias_frames(surf, n_grid=16)
        # Frame 0: snap_wgt[0] = 0 * 1.0 = 0 for all particles
        assert frames.mask[0].all(), "round-0 frame should be entirely masked"

    def test_f_sign_after_deposits(self):
        # After deposits V > 0 at the centroid; F = -(gamma/(gamma-1)) * V < 0
        surf = _fake_surface(n_rounds=6, deposit_weight=2.0, kT=1.0, delta_T=4.0)
        frames = bias_frames(surf, n_grid=32)
        # At least one unmasked cell in the last frame should have F < 0
        last = frames[-1]
        unmasked = last[~last.mask]
        assert len(unmasked) > 0
        assert unmasked.min() < 0.0, "F should be negative where bias is deposited"

    def test_f_scale_factor(self):
        # Verify the exact scale: kT=1, delta_T=4 -> gamma=5, scale = -(5/4) = -1.25
        from hifuku.analysis2d import _data_bounds
        from hifuku.kernel_particle import KernelParticleSurface
        surf = _fake_surface(n_rounds=2, deposit_weight=3.0, kT=1.0, delta_T=4.0)
        n_grid = 8
        frames = bias_frames(surf, n_grid=n_grid)
        kps = KernelParticleSurface(surf.bias_round_positions[-1], surf.h)
        kps._weights[:] = surf.bias_round_weights[-1]
        expected_scale = -(5.0 / 4.0)  # gamma=5, gamma-1=4
        # Build the same data-driven grid axes that bias_frames uses so we
        # evaluate kps and read frames at the identical point.
        all_pos = surf.bias_round_positions.reshape(-1, 2)
        l1min, l1max, l2min, l2max = _data_bounds(all_pos, margin=surf.h)
        lam1_ax = np.linspace(l1min, l1max, n_grid)
        lam2_ax = np.linspace(l2min, l2max, n_grid)
        idx1 = int(np.argmin(np.abs(lam1_ax - 1.0 / 3.0)))
        idx2 = int(np.argmin(np.abs(lam2_ax - 1.0 / 3.0)))
        grid_pt = np.array([[lam1_ax[idx1], lam2_ax[idx2]]])
        V_at_grid = float(kps.evaluate_batch(grid_pt)[0])
        F_at_grid = float(frames[-1, idx1, idx2])
        if not frames.mask[-1, idx1, idx2]:
            assert abs(F_at_grid - expected_scale * V_at_grid) < 1e-9

    def test_returns_masked_array(self):
        surf = _fake_surface(n_rounds=3)
        frames = bias_frames(surf, n_grid=16)
        assert isinstance(frames, np.ma.MaskedArray)

    def test_data_dtype_float64(self):
        surf = _fake_surface(n_rounds=3)
        frames = bias_frames(surf, n_grid=16)
        assert frames.dtype == np.float64

    def test_increasing_bias_over_rounds(self):
        # As round index increases, the unmasked maximum |F| must be non-decreasing
        surf = _fake_surface(n_rounds=6, deposit_weight=1.0, kT=1.0, delta_T=4.0)
        frames = bias_frames(surf, n_grid=24)
        abs_max = []
        for r in range(7):
            fr = frames[r]
            unmasked = fr[~fr.mask]
            abs_max.append(float(np.abs(unmasked).max()) if len(unmasked) else 0.0)
        # Each round should be >= the previous (weight only increases)
        for r in range(1, 7):
            assert abs_max[r] >= abs_max[r - 1] - 1e-12, (
                f"round {r} max|F|={abs_max[r]:.4f} < round {r-1} max|F|={abs_max[r-1]:.4f}"
            )


# ---------------------------------------------------------------------------
# TestFinalFreeEnergy

class TestFinalFreeEnergy:
    def test_shape_default_grid(self):
        surf = _fake_surface(n_rounds=4)
        F = reweighted_coverage(surf)
        assert F.shape == (DEFAULT_MOVIE_N_GRID, DEFAULT_MOVIE_N_GRID)

    def test_shape_custom_grid(self):
        surf = _fake_surface()
        F = reweighted_coverage(surf, n_grid=32)
        assert F.shape == (32, 32)

    def test_returns_masked_array(self):
        surf = _fake_surface()
        F = reweighted_coverage(surf, n_grid=20)
        assert isinstance(F, np.ma.MaskedArray)

    def test_dtype_float64(self):
        surf = _fake_surface()
        F = reweighted_coverage(surf, n_grid=20)
        assert F.dtype == np.float64

    def test_minimum_is_zero(self):
        surf = _fake_surface(n_rounds=6, deposit_weight=1.5)
        F = reweighted_coverage(surf, n_grid=32)
        unmasked = F[~F.mask]
        assert len(unmasked) > 0
        assert abs(float(unmasked.min())) < 1e-10, (
            f"min(F) = {float(unmasked.min()):.2e}, expected 0"
        )

    def test_zero_density_region_masked(self):
        # Samples confined to the lower-left quadrant mean the upper-right
        # corner (1,1) has zero density and must be masked.
        base = _fake_surface()
        # Override lambda1/lambda2 so all samples lie in [0, 0.4]x[0, 0.4].
        n = len(base.lambda1)
        rng = np.random.default_rng(42)
        pts = rng.uniform(0.0, 0.4, (n, 2))
        from hifuku.surface import LikelihoodSurface
        surf = LikelihoodSurface(
            lambda1=pts[:, 0],
            lambda2=pts[:, 1],
            z_residual=base.z_residual,
            v_now=base.v_now,
            logL=base.logL,
            accepted=base.accepted,
            chain_id=base.chain_id,
            bias_round_positions=base.bias_round_positions,
            bias_round_weights=base.bias_round_weights,
            h=base.h,
            n_chains=base.n_chains,
            n_rounds=base.n_rounds,
            steps_per_round=base.steps_per_round,
            seed=base.seed,
            kT=base.kT,
            delta_T=base.delta_T,
        )
        # Force a narrow bandwidth so the KDE has negligible density at (1,1).
        # Scott's rule gives ~0.5 on 80 samples, which would reach (1,1).
        F = reweighted_coverage(surf, n_grid=16, bandwidth=0.04)
        assert F.mask[-1, -1], "far corner with no sample density should be masked"

    def test_finite_where_unmasked(self):
        surf = _fake_surface(n_rounds=4, deposit_weight=1.0)
        F = reweighted_coverage(surf, n_grid=24)
        unmasked = F[~F.mask]
        assert np.all(np.isfinite(unmasked))

    def test_nonnegative_where_unmasked(self):
        surf = _fake_surface()
        F = reweighted_coverage(surf, n_grid=20)
        unmasked = F[~F.mask]
        assert np.all(unmasked >= -1e-10)

    def test_custom_bandwidth_accepted(self):
        surf = _fake_surface()
        F1 = reweighted_coverage(surf, n_grid=16, bandwidth="scott")
        F2 = reweighted_coverage(surf, n_grid=16, bandwidth="silverman")
        # Both must return the same shape; values may differ
        assert F1.shape == F2.shape

    def test_uniform_v_now_fallback(self):
        # When v_now is all zero, weights are uniform; F should still be returned
        surf = _fake_surface()
        surf_zero = type(surf).__class__   # avoid mutating the dataclass
        # Build a copy with v_now = 0
        from hifuku.surface import LikelihoodSurface
        flat = LikelihoodSurface(
            lambda1=surf.lambda1,
            lambda2=surf.lambda2,
            z_residual=surf.z_residual,
            v_now=np.zeros_like(surf.v_now),
            logL=surf.logL,
            accepted=surf.accepted,
            chain_id=surf.chain_id,
            bias_round_positions=surf.bias_round_positions,
            bias_round_weights=surf.bias_round_weights,
            h=surf.h,
            n_chains=surf.n_chains,
            n_rounds=surf.n_rounds,
            steps_per_round=surf.steps_per_round,
            seed=surf.seed,
            kT=surf.kT,
            delta_T=surf.delta_T,
        )
        F = reweighted_coverage(flat, n_grid=16)
        assert F.shape == (16, 16)
        unmasked = F[~F.mask]
        assert len(unmasked) > 0
        assert abs(float(unmasked.min())) < 1e-10


# ---------------------------------------------------------------------------
# TestMinimumCoincidence - final F minimum near bias-derived minimum

class TestMinimumCoincidence:
    def test_argmin_in_same_region(self):
        """
        The argmin of reweighted_coverage should be in the same broad region
        as the minimum of the last movie frame.

        We deposit strongly at the centroid (1/3, 1/3), so both estimates
        should identify that region as the most stable.
        """
        n_grid = 32
        surf = _fake_surface(n_rounds=10, n_max=16, deposit_weight=5.0,
                             n_chains=4, steps_per_round=20, kT=1.0, delta_T=4.0,
                             use_surface_vnow=True)

        frames = bias_frames(surf, n_grid=n_grid)
        F_final = reweighted_coverage(surf, n_grid=n_grid)

        # Last movie frame minimum
        last = frames[-1]
        unmasked_last = np.where(~last.mask)
        if len(unmasked_last[0]) == 0:
            pytest.skip("last movie frame entirely masked")
        movie_min_idx = np.argmin(last.data[~last.mask])
        mi = unmasked_last[0][movie_min_idx]
        mj = unmasked_last[1][movie_min_idx]

        # reweighted_coverage minimum
        unmasked_fe = np.where(~F_final.mask)
        if len(unmasked_fe[0]) == 0:
            pytest.skip("final free energy entirely masked")
        fe_min_idx = np.argmin(F_final.data[~F_final.mask])
        fi = unmasked_fe[0][fe_min_idx]
        fj = unmasked_fe[1][fe_min_idx]

        # Both minima should be within n_grid/4 grid cells of each other
        tolerance = n_grid // 4
        dist = max(abs(int(mi) - int(fi)), abs(int(mj) - int(fj)))
        assert dist <= tolerance, (
            f"movie min at ({mi},{mj}), final_fe min at ({fi},{fj}); "
            f"Chebyshev distance {dist} > tolerance {tolerance}"
        )


# ---------------------------------------------------------------------------
# TestFinalFreeEnergyRobustness
#
# Covers three failure modes found in production:
#   1. ESS collapse: TP weights degenerate to one sample (ESS < 2), which
#      causes numpy's weighted covariance to have DF=0 and produce NaN,
#      making gaussian_kde raise ValueError ("array must not contain infs
#      or NaNs").  Fix: check Kish ESS before calling gaussian_kde and fall
#      back to uniform weights when ESS < 2.
#
#   2. ValueError (not LinAlgError): scipy's gaussian_kde raises ValueError
#      when the weighted covariance contains NaN/inf.  The original except
#      clause only caught LinAlgError, so this slipped through.
#      Fix: catch (LinAlgError, ValueError) at every retry level.
#
#   3. Degenerate data + uniform weights: even with uniform weights, if all
#      sample positions are collinear (zero variance in one axis), the data
#      covariance is singular and Cholesky fails.  The jitter fallback adds
#      sigma=1e-4 noise to break degeneracy.  Fix: jitter attempt before
#      returning the all-masked sentinel.

class TestFinalFreeEnergyRobustness:
    @staticmethod
    def _surf_with_collapsed_weights(n=500, seed=0):
        """Surface where all TP weight collapses onto one sample (ESS=1)."""
        from hifuku.surface import LikelihoodSurface
        rng = np.random.default_rng(seed)
        h = 0.25
        pts = rng.uniform(0.0, 1.0, (n, 2))
        # v_now: one sample has a huge value, all others zero.
        # After log-sum-exp shift: one weight=1, rest=exp(-huge)~0 → ESS≈1.
        v_now = np.zeros(n, dtype=np.float64)
        v_now[0] = 1e6
        n_rounds, n_max, n_chains, spr = 4, 16, 2, n // (4 * 2)
        snap_pos = np.tile(
            np.tile(np.array([1/3, 1/3]), (n_max, 1)),
            (n_rounds + 1, 1, 1),
        )
        snap_wgt = np.zeros((n_rounds + 1, n_max), dtype=np.float64)
        snap_wgt[1:, 0] = 1.0
        return LikelihoodSurface(
            lambda1=pts[:, 0], lambda2=pts[:, 1],
            z_residual=np.zeros(n), v_now=v_now,
            logL=rng.uniform(-200.0, -100.0, n),
            accepted=rng.integers(0, 2, size=n, dtype=bool),
            chain_id=np.zeros(n, dtype=np.int32),
            bias_round_positions=snap_pos, bias_round_weights=snap_wgt,
            h=h, n_chains=n_chains, n_rounds=n_rounds,
            steps_per_round=spr, seed=seed, kT=1.0, delta_T=4.0,
        )

    @staticmethod
    def _surf_with_collinear_samples(n=200, seed=1):
        """Surface where all sample lambda1 values are identical (zero variance)."""
        from hifuku.surface import LikelihoodSurface
        rng = np.random.default_rng(seed)
        h = 0.25
        # All lam1=0.5 exactly - data lies on a vertical line, covariance singular.
        lam1 = np.full(n, 0.5, dtype=np.float64)
        lam2 = rng.uniform(0.0, 1.0, n)
        n_rounds, n_max, n_chains, spr = 4, 16, 2, n // (4 * 2)
        snap_pos = np.tile(
            np.tile(np.array([0.5, 0.5]), (n_max, 1)),
            (n_rounds + 1, 1, 1),
        )
        snap_wgt = np.zeros((n_rounds + 1, n_max), dtype=np.float64)
        snap_wgt[1:, 0] = 1.0
        return LikelihoodSurface(
            lambda1=lam1, lambda2=lam2,
            z_residual=np.zeros(n),
            v_now=rng.uniform(0.0, 1.0, n),  # ESS well above 2
            logL=rng.uniform(-200.0, -100.0, n),
            accepted=rng.integers(0, 2, size=n, dtype=bool),
            chain_id=np.zeros(n, dtype=np.int32),
            bias_round_positions=snap_pos, bias_round_weights=snap_wgt,
            h=h, n_chains=n_chains, n_rounds=n_rounds,
            steps_per_round=spr, seed=seed, kT=1.0, delta_T=4.0,
        )

    def test_ess_collapse_does_not_crash(self):
        """ESS≈1 must not crash; falls back to uniform weights and returns a result."""
        surf = self._surf_with_collapsed_weights()
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            F = reweighted_coverage(surf, n_grid=16)
        assert isinstance(F, np.ma.MaskedArray)
        assert F.shape == (16, 16)

    def test_ess_collapse_returns_valid_grid(self):
        """With ESS collapse the uniform-weight fallback must produce unmasked cells."""
        surf = self._surf_with_collapsed_weights()
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            F = reweighted_coverage(surf, n_grid=16)
        unmasked = F[~F.mask]
        assert len(unmasked) > 0, "ESS-fallback grid should have unmasked cells"
        assert np.all(np.isfinite(unmasked))

    def test_ess_collapse_minimum_is_zero(self):
        """The uniform-weight fallback grid must still satisfy min(F)==0."""
        surf = self._surf_with_collapsed_weights()
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            F = reweighted_coverage(surf, n_grid=16)
        unmasked = F[~F.mask]
        if len(unmasked) > 0:
            assert abs(float(unmasked.min())) < 1e-10

    def test_valueerror_from_nan_covariance_caught(self):
        """ValueError (not LinAlgError) from nan covariance must be caught."""
        # Replicate the production failure: collapsed weights → DF=0 → nan cov
        # → ValueError("array must not contain infs or NaNs").
        from hifuku.analysis2d import reweighted_coverage as ffe
        from scipy.stats import gaussian_kde
        # Direct smoke test: if the function completes without raising, the
        # except clause for ValueError is working.
        surf = self._surf_with_collapsed_weights()
        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = ffe(surf, n_grid=16)
        except ValueError as e:
            pytest.fail(f"ValueError leaked from reweighted_coverage: {e}")

    def test_collinear_samples_jitter_fallback(self):
        """Collinear samples (singular data covariance) must not crash; jitter rescues.

        The jitter adds sigma=1e-4 to pts_samples so the data covariance is
        non-singular and gaussian_kde can proceed.  The resulting KDE has an
        extremely narrow bandwidth (~1e-5) in the degenerate axis, so most
        grid cells evaluate to density≈0 and stay masked.  The important
        invariant is that the function returns a MaskedArray without raising.
        """
        surf = self._surf_with_collinear_samples()
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            F = reweighted_coverage(surf, n_grid=16)
        # Must return a MaskedArray with the right shape and not raise.
        assert isinstance(F, np.ma.MaskedArray)
        assert F.shape == (16, 16)
        # Any unmasked cells that do appear must be finite and non-negative.
        unmasked = F[~F.mask]
        if len(unmasked) > 0:
            assert np.all(np.isfinite(unmasked))
            assert np.all(unmasked >= -1e-10)
