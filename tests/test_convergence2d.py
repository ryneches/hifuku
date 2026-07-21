"""
Tests for convergence2d.py: converged_2d W3/W4 snapshot gate.

Oracle strategy
---------------
All tests construct synthetic LikelihoodSurface objects directly (no MCMC
needed).  The key facts under test are:

  1. Identical W3/W4 bias surfaces give dF_max = 0 (converged).
  2. A deliberately shifted W4 surface gives dF_max >> 2 (not converged).
  3. The 90%-TW-mass filter excludes low-weight tail samples:
       High-v_now W4 samples sit near particles where W3 == W4 (dF = 0).
       Low-v_now W4 samples sit near a particle where W3 != W4 (dF >> 2).
       After filtering, only the high-weight cluster survives -> converged.
  4. Edge cases: too few rounds or no accepted W4 samples return (False, nan, None).

Fixture layout (n_rounds=8, n_chains=2, steps_per_round=2, kT=1, delta_T=4):
  n_total  = 32
  w_len    = 2
  w3_idx   = 4
  w4_idx   = 6
  W4 flat  = [24, 32)  (8 samples)
  N_max    = 4 particles, h = 0.5
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hifuku.convergence2d import converged_2d
from hifuku.kernel_particle import KernelParticleSurface
from hifuku.surface import LikelihoodSurface

# ---------------------------------------------------------------------------
# Shared fixture parameters

N_ROUNDS = 8
N_CHAINS = 2
STEPS = 2
N_TOTAL = N_ROUNDS * N_CHAINS * STEPS  # 32
N_MAX = 4
H = 0.5
KT = 1.0
DELTA_T = 4.0

W_LEN = max(1, N_ROUNDS // 4)   # 2
W3_IDX = 2 * W_LEN              # 4
W4_IDX = 3 * W_LEN              # 6
SPC = STEPS * N_CHAINS           # 4  (samples per round)
W4_START = W4_IDX * SPC         # 24
W4_END = N_ROUNDS * SPC         # 32

# SPH normalisation C for h=0.5
_C = 40.0 / (7.0 * math.pi * H * H)

# gamma and scale factor
GAMMA = (KT + DELTA_T) / KT           # 5.0
GAMMA_RATIO = GAMMA / (GAMMA - 1.0)   # 1.25


# ---------------------------------------------------------------------------
# Helper: build a minimal LikelihoodSurface with controlled W4 samples and snapshots.

def _make_surface(
    *,
    w3_positions: np.ndarray,   # (N_MAX, 2)
    w3_weights: np.ndarray,     # (N_MAX,)
    w4_positions: np.ndarray,   # (N_MAX, 2)
    w4_weights: np.ndarray,     # (N_MAX,)
    w4_lam1: np.ndarray,        # W4-range lambda1 values (len = W4_END - W4_START)
    w4_lam2: np.ndarray,        # W4-range lambda2 values
    w4_v_now: np.ndarray,       # W4-range v_now values
    w4_accepted: np.ndarray,    # W4-range accepted flags (bool)
) -> LikelihoodSurface:
    """Build a LikelihoodSurface stub with the given W4 slice and snapshots."""
    n_snap = N_ROUNDS + 1  # 9

    lam1 = np.zeros(N_TOTAL, dtype=np.float64)
    lam2 = np.zeros(N_TOTAL, dtype=np.float64)
    v_now = np.zeros(N_TOTAL, dtype=np.float64)
    accepted = np.zeros(N_TOTAL, dtype=bool)

    lam1[W4_START:W4_END] = w4_lam1
    lam2[W4_START:W4_END] = w4_lam2
    v_now[W4_START:W4_END] = w4_v_now
    accepted[W4_START:W4_END] = w4_accepted

    # Bias round snapshots: fill unused slots with zeros; set W3 and W4 slots.
    bias_pos = np.zeros((n_snap, N_MAX, 2), dtype=np.float64)
    bias_wts = np.zeros((n_snap, N_MAX), dtype=np.float64)

    bias_pos[W3_IDX] = w3_positions
    bias_wts[W3_IDX] = w3_weights
    bias_pos[W4_IDX] = w4_positions
    bias_wts[W4_IDX] = w4_weights

    return LikelihoodSurface(
        lambda1=lam1,
        lambda2=lam2,
        z_residual=np.zeros(N_TOTAL),
        v_now=v_now,
        logL=np.zeros(N_TOTAL),
        accepted=accepted,
        chain_id=np.zeros(N_TOTAL, dtype=np.int32),
        bias_round_positions=bias_pos,
        bias_round_weights=bias_wts,
        h=H,
        n_chains=N_CHAINS,
        n_rounds=N_ROUNDS,
        steps_per_round=STEPS,
        seed=0,
        kT=KT,
        delta_T=DELTA_T,
    )


# ---------------------------------------------------------------------------
# Reusable particle positions and a sample point for oracle tests.

# Four particles arranged in a 2x2 grid centered near (0.5, 0.5).
_PART_POS = np.array([
    [0.30, 0.30],
    [0.30, 0.70],
    [0.70, 0.30],
    [0.70, 0.70],
], dtype=np.float64)

# W4 accepted sample collocated with particle 0 -> W(0) = C.
_SAMPLE_POS = np.array([0.30, 0.30], dtype=np.float64)


def _surface_w(weight: float, positions: np.ndarray | None = None) -> KernelParticleSurface:
    """Helper: KPS with all particles sharing the same weight."""
    pos = _PART_POS.copy() if positions is None else positions.copy()
    kps = KernelParticleSurface(pos, H)
    kps._weights[:] = weight
    return kps


# ---------------------------------------------------------------------------
# TestConvergedIdentical: W3 == W4 everywhere -> dF_max = 0.

class TestConvergedIdentical:
    def _make(self, weight: float = 1.5) -> LikelihoodSurface:
        # W4 samples: all at _SAMPLE_POS, all accepted, v_now = 2.0.
        n_w4 = W4_END - W4_START
        l1 = np.full(n_w4, _SAMPLE_POS[0])
        l2 = np.full(n_w4, _SAMPLE_POS[1])
        vn = np.full(n_w4, 2.0)
        acc = np.ones(n_w4, dtype=bool)
        return _make_surface(
            w3_positions=_PART_POS.copy(),
            w3_weights=np.full(N_MAX, weight),
            w4_positions=_PART_POS.copy(),
            w4_weights=np.full(N_MAX, weight),
            w4_lam1=l1, w4_lam2=l2, w4_v_now=vn, w4_accepted=acc,
        )

    def test_converged_flag(self):
        converged, _, _ = converged_2d(self._make())
        assert converged is True

    def test_df_max_zero(self):
        _, dF_max, _ = converged_2d(self._make())
        assert math.isfinite(dF_max)
        assert dF_max == pytest.approx(0.0, abs=1e-12)

    def test_trigger_round_is_w4_idx(self):
        _, _, tr = converged_2d(self._make())
        assert tr == W4_IDX

    def test_zero_weights_also_converged(self):
        # Both W3 and W4 have zero weights -> V_W3 = V_W4 = 0 everywhere -> dF = 0.
        converged, dF_max, _ = converged_2d(self._make(weight=0.0))
        assert converged is True
        assert dF_max == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# TestNotConvergedShifted: W3 has zero weights; W4 has large weights -> dF_max >> 2.

class TestNotConvergedShifted:
    def _make(self, w4_weight: float = 3.0) -> LikelihoodSurface:
        # W3 particles at _PART_POS with weight = 0 -> V_W3 = 0 everywhere.
        # W4 particles at _PART_POS with weight = w4_weight.
        # V_W4(_SAMPLE_POS) ~ w4_weight * _C (particle 0 is collocated).
        n_w4 = W4_END - W4_START
        l1 = np.full(n_w4, _SAMPLE_POS[0])
        l2 = np.full(n_w4, _SAMPLE_POS[1])
        vn = np.full(n_w4, 2.0)
        acc = np.ones(n_w4, dtype=bool)
        return _make_surface(
            w3_positions=_PART_POS.copy(),
            w3_weights=np.zeros(N_MAX),
            w4_positions=_PART_POS.copy(),
            w4_weights=np.full(N_MAX, w4_weight),
            w4_lam1=l1, w4_lam2=l2, w4_v_now=vn, w4_accepted=acc,
        )

    def test_not_converged_flag(self):
        converged, _, _ = converged_2d(self._make())
        assert converged is False

    def test_df_max_exceeds_threshold(self):
        _, dF_max, _ = converged_2d(self._make())
        assert dF_max > 2.0

    def test_trigger_round_none(self):
        _, _, tr = converged_2d(self._make())
        assert tr is None

    def test_df_max_matches_oracle(self):
        # V_W3 = 0; V_W4 at collocated particle = w4_weight * W(0) * sum-of-4-particles.
        # Use a KPS directly to get the oracle value.
        w = 2.5
        sr = self._make(w4_weight=w)
        kps_ref = KernelParticleSurface(_PART_POS.copy(), H)
        kps_ref._weights[:] = w
        V_ref = kps_ref.evaluate(_SAMPLE_POS)
        expected_dF = GAMMA_RATIO * abs(V_ref - 0.0)

        _, dF_max, _ = converged_2d(sr)
        assert dF_max == pytest.approx(expected_dF, rel=1e-9)


# ---------------------------------------------------------------------------
# TestTWMassFilter: low-weight tail samples have large dF; they are excluded.

# Particle layout for the TW-mass filter test.  The two key positions must be
# separated by > h = 0.5 so that particle A (near P_HIGH) and particle B
# (near P_TAIL) cannot see each other's V contributions.
#
# With h = 0.5, two positions are out of each other's kernel support when
# their distance exceeds h = 0.5.  Using (0.2, 0.2) and (0.8, 0.8):
#   distance = sqrt(0.36 + 0.36) = sqrt(0.72) ≈ 0.849 > 0.5  ✓
#
# The other two particles at (0.2, 0.8) and (0.8, 0.2) are also > h from
# both P_HIGH and P_TAIL (distance = 0.6), so they do not contribute.

_PART_POS_TWM = np.array([
    [0.2, 0.2],   # particle A: near P_HIGH
    [0.8, 0.8],   # particle B: near P_TAIL
    [0.2, 0.8],   # far from both (dist 0.6 > h = 0.5)
    [0.8, 0.2],   # far from both
], dtype=np.float64)

_P_HIGH = np.array([0.2, 0.2], dtype=np.float64)   # high-v_now cluster
_P_TAIL = np.array([0.8, 0.8], dtype=np.float64)   # low-v_now tail


class TestTWMassFilter:
    """
    6 W4 accepted samples at P_HIGH (0.20, 0.20) with v_now = 12.0.
      particle A at P_HIGH: same weight in W3 and W4 -> dF = 0 here.
    2 W4 accepted samples at P_TAIL (0.80, 0.80) with v_now = 0.0 (tail).
      particle B at P_TAIL: W3 weight = 0, W4 weight = 5 -> dF >> 2 here.

    P_HIGH and P_TAIL are separated by ~0.849 > h = 0.5; the two regions
    cannot see each other's kernel contributions.

    TW weight uses exp(v_now/delta_T) = exp(v_now/4.0):
      high-group:  exp(12.0/4.0) = exp(3.0) ~ 20.09
      tail-group:  exp(0.0/4.0)  = 1.0  (present but low-rank)

    90% mass fraction: 6*20.09 / (6*20.09 + 2*1.0) ≈ 98.4% -> 90% covered
    by the 6 high-weight samples alone.  Tail excluded at cum_frac=0.90.

    cum_frac=1.0 includes the tail samples -> dF_max >> 2 -> not converged.

    Note: tail v_now must not be extremely negative (e.g. -100) because
    exp(-100/4) is below float64 machine epsilon relative to exp(3), so
    the cumulative sum reaches 1.0 in float64 before the tail adds anything
    and they are never selected even at cum_frac=1.0.  v_now=0 keeps the
    tail weight at 1.0, large enough to move the cumsum.
    """

    def _make(self) -> LikelihoodSurface:
        n_w4 = W4_END - W4_START  # 8 samples

        l1 = np.empty(n_w4)
        l2 = np.empty(n_w4)
        vn = np.empty(n_w4)
        acc = np.ones(n_w4, dtype=bool)

        # Indices 0..5: high-weight cluster at P_HIGH; v_now = 3*DELTA_T so
        # that exp(v_now/DELTA_T) = exp(3) ~ 20.09 (same discrimination as
        # the original test had with exp(v_now/kT) and v_now=3, kT=1).
        l1[:6] = _P_HIGH[0]
        l2[:6] = _P_HIGH[1]
        vn[:6] = 3.0 * DELTA_T   # 12.0

        # Indices 6..7: tail samples at P_TAIL with v_now = 0 (TW weight = 1.0).
        l1[6:] = _P_TAIL[0]
        l2[6:] = _P_TAIL[1]
        vn[6:] = 0.0

        # W3: particle A has weight w_same; particle B has weight = 0.
        w3_wts = np.array([1.5, 0.0, 0.0, 0.0])

        # W4: particle A unchanged; particle B gets large weight -> dF >> 2 at P_TAIL.
        w4_wts = np.array([1.5, 5.0, 0.0, 0.0])

        return _make_surface(
            w3_positions=_PART_POS_TWM.copy(),
            w3_weights=w3_wts,
            w4_positions=_PART_POS_TWM.copy(),
            w4_weights=w4_wts,
            w4_lam1=l1, w4_lam2=l2, w4_v_now=vn, w4_accepted=acc,
        )

    def test_converged_with_filter(self):
        converged, dF_max, tr = converged_2d(self._make(), cum_frac=0.90)
        assert converged is True
        assert math.isfinite(dF_max)
        assert tr == W4_IDX

    def test_not_converged_at_full_coverage(self):
        # Include all samples (cum_frac=1.0): tail sample pushes dF_max >> 2.
        converged, dF_max, _ = converged_2d(self._make(), cum_frac=1.0)
        assert dF_max > 2.0
        assert converged is False

    def test_high_weight_samples_drive_selection(self):
        # At 90% mass, dF_max should be near 0 (only high-weight cluster selected).
        _, dF_max, _ = converged_2d(self._make(), cum_frac=0.90)
        assert dF_max < 0.5


# ---------------------------------------------------------------------------
# TestEdgeCases

class TestEdgeCases:
    def _stub(self, n_rounds: int, accepted: np.ndarray | None = None) -> LikelihoodSurface:
        n_total = n_rounds * N_CHAINS * STEPS
        n_snap = n_rounds + 1
        acc = np.ones(n_total, dtype=bool) if accepted is None else accepted
        return LikelihoodSurface(
            lambda1=np.full(n_total, 0.3),
            lambda2=np.full(n_total, 0.3),
            z_residual=np.zeros(n_total),
            v_now=np.ones(n_total),
            logL=np.zeros(n_total),
            accepted=acc,
            chain_id=np.zeros(n_total, dtype=np.int32),
            bias_round_positions=np.zeros((n_snap, N_MAX, 2)),
            bias_round_weights=np.zeros((n_snap, N_MAX)),
            h=H,
            n_chains=N_CHAINS,
            n_rounds=n_rounds,
            steps_per_round=STEPS,
            seed=0,
            kT=KT,
            delta_T=DELTA_T,
        )

    def test_too_few_rounds_returns_nan(self):
        # n_rounds = 3 -> w4_idx = 3 >= 3 -> early exit.
        converged, dF_max, tr = converged_2d(self._stub(n_rounds=3))
        assert converged is False
        assert math.isnan(dF_max)
        assert tr is None

    def test_no_accepted_w4_samples_returns_nan(self):
        n_total = N_ROUNDS * N_CHAINS * STEPS
        acc = np.ones(n_total, dtype=bool)
        # Zero out W4 range.
        acc[W4_START:W4_END] = False
        converged, dF_max, tr = converged_2d(self._stub(n_rounds=N_ROUNDS, accepted=acc))
        assert converged is False
        assert math.isnan(dF_max)
        assert tr is None

    def test_exact_threshold_boundary(self):
        # Manually target dF_max just below threshold: adjust w4_weight so that
        # gamma_ratio * V_W4 = df_thresh - epsilon (converged).
        # V_W4 at _SAMPLE_POS ~ w4_weight * evaluate(_SAMPLE_POS) with unit weight.
        kps_unit = KernelParticleSurface(_PART_POS.copy(), H)
        kps_unit._weights[:] = 1.0
        V_unit = kps_unit.evaluate(_SAMPLE_POS)

        # Target dF just below 2.0 (W3 weight = 0 so dF = gamma_ratio * V_W4).
        target_dF = 1.99
        w4_weight = target_dF / (GAMMA_RATIO * V_unit)

        n_w4 = W4_END - W4_START
        sr = _make_surface(
            w3_positions=_PART_POS.copy(),
            w3_weights=np.zeros(N_MAX),
            w4_positions=_PART_POS.copy(),
            w4_weights=np.full(N_MAX, w4_weight),
            w4_lam1=np.full(n_w4, _SAMPLE_POS[0]),
            w4_lam2=np.full(n_w4, _SAMPLE_POS[1]),
            w4_v_now=np.ones(n_w4),
            w4_accepted=np.ones(n_w4, dtype=bool),
        )
        converged, dF_max, _ = converged_2d(sr)
        assert dF_max < 2.0
        assert converged is True

    def test_custom_df_thresh(self):
        # With a custom threshold of 0.5, a small dF should fail.
        n_w4 = W4_END - W4_START
        kps_unit = KernelParticleSurface(_PART_POS.copy(), H)
        kps_unit._weights[:] = 1.0
        V_unit = kps_unit.evaluate(_SAMPLE_POS)

        # Target dF around 1.0 (well below default 2.0 but above 0.5).
        w4_weight = 1.0 / (GAMMA_RATIO * V_unit)
        sr = _make_surface(
            w3_positions=_PART_POS.copy(),
            w3_weights=np.zeros(N_MAX),
            w4_positions=_PART_POS.copy(),
            w4_weights=np.full(N_MAX, w4_weight),
            w4_lam1=np.full(n_w4, _SAMPLE_POS[0]),
            w4_lam2=np.full(n_w4, _SAMPLE_POS[1]),
            w4_v_now=np.ones(n_w4),
            w4_accepted=np.ones(n_w4, dtype=bool),
        )
        # Default threshold (2.0): converged.
        c2, _, _ = converged_2d(sr, df_thresh=2.0)
        assert c2 is True
        # Tight threshold (0.5): not converged.
        c05, _, _ = converged_2d(sr, df_thresh=0.5)
        assert c05 is False

    def test_minimum_valid_rounds(self):
        # n_rounds = 4: w4_idx = 3 < 4 -> proceeds; surfaces are flat (all zero) -> dF = 0.
        sr = self._stub(n_rounds=4)
        converged, dF_max, tr = converged_2d(sr)
        assert converged is True
        assert dF_max == pytest.approx(0.0, abs=1e-12)
        w4_idx_expected = 3 * max(1, 4 // 4)  # 3
        assert tr == w4_idx_expected


# ---------------------------------------------------------------------------
# TestWindowIndexing: verify W3/W4 index arithmetic at different n_rounds.

class TestWindowIndexing:
    @pytest.mark.parametrize("n_rounds,expected_w4", [
        (4,   3),
        (8,   6),
        (12,  9),
        (16, 12),
    ])
    def test_trigger_round_is_w4_idx(self, n_rounds, expected_w4):
        n_total = n_rounds * N_CHAINS * STEPS
        n_snap = n_rounds + 1
        sr = LikelihoodSurface(
            lambda1=np.full(n_total, 0.3),
            lambda2=np.full(n_total, 0.3),
            z_residual=np.zeros(n_total),
            v_now=np.ones(n_total),
            logL=np.zeros(n_total),
            accepted=np.ones(n_total, dtype=bool),
            chain_id=np.zeros(n_total, dtype=np.int32),
            bias_round_positions=np.zeros((n_snap, N_MAX, 2)),
            bias_round_weights=np.zeros((n_snap, N_MAX)),
            h=H,
            n_chains=N_CHAINS,
            n_rounds=n_rounds,
            steps_per_round=STEPS,
            seed=0,
            kT=KT,
            delta_T=DELTA_T,
        )
        # All flat (zero bias) -> dF_max = 0 -> converged; trigger_round = w4_idx.
        converged, dF_max, tr = converged_2d(sr)
        assert converged is True
        assert dF_max == pytest.approx(0.0, abs=1e-12)
        assert tr == expected_w4


# ---------------------------------------------------------------------------
# TestGammaRatioFormula

class TestGammaRatioFormula:
    def test_gamma_ratio_matches_kT_delta_T(self):
        # Directly verify the dF formula matches the analytic expectation.
        # Use a single W4 sample collocated with particle 0.
        # V_W3 = 0 (zero weights), V_W4 = known from KPS oracle.
        kT_test = 2.0
        delta_T_test = 6.0
        gamma_test = (kT_test + delta_T_test) / kT_test  # 4.0
        gamma_ratio_test = gamma_test / (gamma_test - 1.0)  # 4/3

        w4_weight = 1.0
        n_w4 = W4_END - W4_START

        kps_oracle = KernelParticleSurface(_PART_POS.copy(), H)
        kps_oracle._weights[:] = w4_weight
        V_oracle = kps_oracle.evaluate(_SAMPLE_POS)
        expected_dF = gamma_ratio_test * V_oracle

        sr_orig = _make_surface(
            w3_positions=_PART_POS.copy(),
            w3_weights=np.zeros(N_MAX),
            w4_positions=_PART_POS.copy(),
            w4_weights=np.full(N_MAX, w4_weight),
            w4_lam1=np.full(n_w4, _SAMPLE_POS[0]),
            w4_lam2=np.full(n_w4, _SAMPLE_POS[1]),
            w4_v_now=np.ones(n_w4),
            w4_accepted=np.ones(n_w4, dtype=bool),
        )
        # Rebuild with different kT and delta_T.
        import dataclasses
        sr = dataclasses.replace(sr_orig, kT=kT_test, delta_T=delta_T_test)

        _, dF_max, _ = converged_2d(sr)
        assert dF_max == pytest.approx(expected_dF, rel=1e-9)
