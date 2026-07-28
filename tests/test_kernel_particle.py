"""
Tests for kernel_particle.py.

Key oracles:
  - evaluate() matches a brute-force sum over all particles (no spatial hash).
  - deposit() scatters its weight onto fixed particles; the total weight rises by
    exactly the deposit magnitude and no particle moves.
  - N_max never changes across any number of deposits.
  - Kernel W integrates to approximately 1 on a fine grid.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from hifuku.kernel_particle import KernelParticleSurface


# ---------------------------------------------------------------------------
# Brute-force oracle helpers (no spatial hash, no early exit)

def _brute_eval(positions: np.ndarray, weights: np.ndarray, h: float,
                point: np.ndarray) -> float:
    """Reference bias V at point using a direct sum (no hash)."""
    v = 0.0
    for j in range(len(positions)):
        r = float(np.linalg.norm(point - positions[j]))
        q = r / h
        if q < 0.5:
            v += weights[j] * (1.0 - 6.0 * q * q + 6.0 * q * q * q)
        elif q < 1.0:
            tmp = 1.0 - q
            v += weights[j] * 2.0 * tmp * tmp * tmp
    return v


def _brute_lapW(h: float, q: float) -> float:
    sigma = 40.0 / (7.0 * math.pi * h ** 4)
    if q >= 1.0:
        return 0.0
    if q < 0.5:
        return sigma * (-24.0 + 54.0 * q)
    return sigma * 6.0 * (1.0 - q) * (3.0 * q - 1.0) / q


def _brute_laplacian(positions: np.ndarray, weights: np.ndarray, h: float,
                     i: int) -> float:
    """Reference Laplacian estimator (no spatial hash)."""
    ci = positions[i]
    ai = weights[i]
    lap = 0.0
    for j in range(len(positions)):
        if j == i:
            continue
        r = float(np.linalg.norm(ci - positions[j]))
        q = r / h
        if q < 1.0:
            lap += (ai - weights[j]) * _brute_lapW(h, q)
    return lap


def _make_surface(positions: np.ndarray, h: float, weights: np.ndarray | None = None
                  ) -> KernelParticleSurface:
    s = KernelParticleSurface(positions, h)
    if weights is not None:
        s._weights[:] = weights
    return s


# ---------------------------------------------------------------------------
# TestKernelW

class TestKernelW:
    def test_w_at_origin_max(self):
        s = KernelParticleSurface(np.zeros((1, 2)), 0.5)
        assert s._W(0.0) == pytest.approx(1.0)

    def test_w_at_boundary_zero(self):
        s = KernelParticleSurface(np.zeros((1, 2)), 1.0)
        assert s._W(1.0) == 0.0

    def test_w_beyond_support_zero(self):
        s = KernelParticleSurface(np.zeros((1, 2)), 1.0)
        for q in (1.0, 1.5, 2.0, 100.0):
            assert s._W(q) == 0.0

    def test_w_nonneg(self):
        s = KernelParticleSurface(np.zeros((1, 2)), 1.0)
        for q in np.linspace(0.0, 1.0, 100):
            assert s._W(float(q)) >= 0.0

    def test_w_continuity_at_half(self):
        h = 0.7
        s = KernelParticleSurface(np.zeros((1, 2)), h)
        eps = 1e-9
        assert s._W(0.5 - eps) == pytest.approx(s._W(0.5 + eps), rel=1e-5)

    def test_w_integrates_to_expected(self):
        """phi integrates to 7*pi*h^2/40 (= 1/C_sph) over R^2."""
        h = 0.4
        C_sph = 40.0 / (7.0 * math.pi * h * h)
        expected = 1.0 / C_sph
        s = KernelParticleSurface(np.array([[0.0, 0.0]]), h)
        s._weights[0] = 1.0

        n = 400
        xs = np.linspace(-h, h, n)
        dx = xs[1] - xs[0]
        total = sum(
            s.evaluate(np.array([xi, yi])) * dx * dx
            for xi in xs
            for yi in xs
        )
        assert total == pytest.approx(expected, rel=5e-3)


# ---------------------------------------------------------------------------
# TestLapW

class TestLapW:
    def _s(self, h: float = 1.0) -> KernelParticleSurface:
        return KernelParticleSurface(np.zeros((1, 2)), h)

    def test_lapw_continuity_at_half(self):
        h = 0.8
        s = self._s(h)
        eps = 1e-8
        assert s._lapW(0.5 - eps) == pytest.approx(s._lapW(0.5 + eps), rel=1e-4)

    def test_lapw_at_origin(self):
        h = 0.6
        s = self._s(h)
        sigma = 40.0 / (7.0 * math.pi * h ** 4)
        assert s._lapW(0.0) == pytest.approx(sigma * (-24.0), rel=1e-10)

    def test_lapw_at_boundary_zero(self):
        assert self._s()._lapW(1.0) == 0.0

    def test_lapw_beyond_support_zero(self):
        s = self._s()
        for q in (1.0, 1.5, 2.0):
            assert s._lapW(q) == 0.0

    def test_lapw_negative_at_small_q(self):
        # lapW is negative near q=0 (concave peak)
        s = self._s()
        assert s._lapW(0.1) < 0.0

    def test_lapw_positive_at_large_q(self):
        # lapW is positive for q closer to 1 (annular region)
        s = self._s()
        assert s._lapW(0.8) > 0.0

    def test_lapw_sign_change_inside_support(self):
        # lapW changes sign between q=0 and q=1; zero crossing near q=24/54=4/9
        s = self._s()
        assert s._lapW(0.1) < 0.0 < s._lapW(0.9)

    @given(
        st.floats(min_value=0.0, max_value=0.99, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.1, max_value=2.0, allow_nan=False, allow_infinity=False),
    )
    def test_lapw_matches_brute_force(self, q, h):
        s = KernelParticleSurface(np.zeros((1, 2)), h)
        assert s._lapW(q) == pytest.approx(_brute_lapW(h, q), rel=1e-10, abs=1e-50)


# ---------------------------------------------------------------------------
# TestEvaluate

class TestEvaluate:
    def test_zero_weights_zero_value(self):
        pos = np.array([[0.0, 0.0], [0.5, 0.5]])
        s = KernelParticleSurface(pos, 1.0)
        assert s.evaluate(np.array([0.2, 0.2])) == 0.0

    def test_single_particle_at_origin(self):
        h = 0.5
        s = KernelParticleSurface(np.array([[0.0, 0.0]]), h)
        s._weights[0] = 2.0
        v = s.evaluate(np.array([0.0, 0.0]))
        expected = 2.0 * s._W(0.0)
        assert v == pytest.approx(expected, rel=1e-10)

    def test_query_far_from_all_particles_is_zero(self):
        pos = np.array([[0.0, 0.0], [0.1, 0.1]])
        s = _make_surface(pos, 0.3, np.ones(2))
        # Query at (5.0, 5.0): all particles more than 0.3 away
        assert s.evaluate(np.array([5.0, 5.0])) == 0.0

    def test_evaluate_matches_brute_force_simple(self):
        h = 0.6
        pos = np.array([[0.0, 0.0], [0.4, 0.0], [0.0, 0.4]])
        w = np.array([1.0, 2.0, 0.5])
        s = _make_surface(pos, h, w)
        query = np.array([0.2, 0.1])
        assert s.evaluate(query) == pytest.approx(_brute_eval(pos, w, h, query), rel=1e-10)

    def test_evaluate_nonneg(self):
        h = 0.5
        pos = np.random.default_rng(42).uniform(-1, 1, (10, 2))
        w = np.abs(np.random.default_rng(42).standard_normal(10))
        s = _make_surface(pos, h, w)
        for _ in range(20):
            q = np.random.default_rng(42).uniform(-1, 1, 2)
            assert s.evaluate(q) >= -1e-14

    def test_evaluate_batch_consistency(self):
        h = 0.7
        pos = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]])
        w = np.array([1.0, 0.5, 0.3])
        s = _make_surface(pos, h, w)
        points = np.array([[0.1, 0.1], [0.4, 0.1], [0.0, 0.3]])
        batch = s.evaluate_batch(points)
        for i, p in enumerate(points):
            assert batch[i] == pytest.approx(s.evaluate(p), rel=1e-12)

    @given(st.data())
    @settings(max_examples=150)
    def test_evaluate_matches_brute_force_hypothesis(self, data):
        N = data.draw(st.integers(min_value=1, max_value=12))
        h = data.draw(st.floats(min_value=0.1, max_value=2.0,
                                allow_nan=False, allow_infinity=False))
        raw_pos = data.draw(
            st.lists(
                st.tuples(
                    st.floats(-2.0, 2.0, allow_nan=False, allow_infinity=False),
                    st.floats(-2.0, 2.0, allow_nan=False, allow_infinity=False),
                ),
                min_size=N, max_size=N,
            )
        )
        raw_w = data.draw(
            st.lists(
                st.floats(0.0, 5.0, allow_nan=False, allow_infinity=False),
                min_size=N, max_size=N,
            )
        )
        qx = data.draw(st.floats(-2.0, 2.0, allow_nan=False, allow_infinity=False))
        qy = data.draw(st.floats(-2.0, 2.0, allow_nan=False, allow_infinity=False))

        pos = np.array(raw_pos)
        w = np.array(raw_w)
        query = np.array([qx, qy])

        s = _make_surface(pos, h, w)
        assert s.evaluate(query) == pytest.approx(
            _brute_eval(pos, w, h, query), rel=1e-9, abs=1e-12
        )


# ---------------------------------------------------------------------------
# TestLaplacian

class TestLaplacian:
    def test_all_zero_weights_zero_laplacian(self):
        pos = np.array([[0.0, 0.0], [0.3, 0.0]])
        s = KernelParticleSurface(pos, 1.0)  # all weights = 0
        assert s.laplacian(0) == 0.0
        assert s.laplacian(1) == 0.0

    def test_isolated_particle_zero_laplacian(self):
        # Particle i far from all others: no neighbors within h -> lap = 0
        pos = np.array([[0.0, 0.0], [10.0, 0.0]])
        s = _make_surface(pos, 1.0, np.array([1.0, 2.0]))
        assert s.laplacian(0) == 0.0
        assert s.laplacian(1) == 0.0

    def test_laplacian_nonzero_with_neighbors(self):
        h = 1.0
        pos = np.array([[0.0, 0.0], [0.5, 0.0]])
        w = np.array([5.0, 0.0])  # particle 0 has high weight, particle 1 zero
        s = _make_surface(pos, h, w)
        lap0 = s.laplacian(0)  # peak -> should have nonzero Laplacian
        assert lap0 != 0.0

    def test_laplacian_matches_brute_force(self):
        h = 0.8
        pos = np.array([[0.0, 0.0], [0.4, 0.0], [0.0, 0.5], [0.7, 0.3]])
        w = np.array([3.0, 1.0, 2.0, 0.5])
        s = _make_surface(pos, h, w)
        for i in range(4):
            assert s.laplacian(i) == pytest.approx(
                _brute_laplacian(pos, w, h, i), rel=1e-10, abs=1e-14
            )

    @given(st.data())
    @settings(max_examples=100)
    def test_laplacian_matches_brute_force_hypothesis(self, data):
        N = data.draw(st.integers(min_value=2, max_value=10))
        h = data.draw(st.floats(0.2, 2.0, allow_nan=False, allow_infinity=False))
        raw_pos = data.draw(
            st.lists(
                st.tuples(st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
                          st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False)),
                min_size=N, max_size=N,
            )
        )
        raw_w = data.draw(
            st.lists(st.floats(0.0, 5.0, allow_nan=False, allow_infinity=False),
                     min_size=N, max_size=N)
        )
        idx = data.draw(st.integers(0, N - 1))

        pos = np.array(raw_pos)
        w = np.array(raw_w)
        s = _make_surface(pos, h, w)

        assert s.laplacian(idx) == pytest.approx(
            _brute_laplacian(pos, w, h, idx), rel=1e-9, abs=1e-13
        )


# ---------------------------------------------------------------------------
# TestDeposit

class TestDeposit:
    def test_n_max_unchanged_after_deposit(self):
        pos = np.random.default_rng(0).uniform(-1, 1, (8, 2))
        s = KernelParticleSurface(pos, 0.5)
        for _ in range(20):
            s.deposit(np.array([0.0, 0.0]), 1.0)
        assert s.N_max == 8

    def test_positions_unchanged_on_deposit(self):
        pos = np.random.default_rng(1).uniform(-1, 1, (10, 2))
        s = KernelParticleSurface(pos, 0.5)
        before = s.positions.copy()
        for _ in range(15):
            s.deposit(np.array([0.1, -0.2]), 0.5)
        np.testing.assert_array_equal(s.positions, before)

    def test_deposit_raises_surface_at_particle(self):
        # A deposit within range of a particle raises V there.
        h = 0.5
        pos = np.array([[0.0, 0.0], [2.0, 0.0]])
        s = KernelParticleSurface(pos, h)
        assert s.evaluate(np.array([0.0, 0.0])) == 0.0
        s.deposit(np.array([0.1, 0.0]), 1.0)   # 0.1 < h of particle 0
        assert s.evaluate(np.array([0.0, 0.0])) > 0.0

    def test_scatter_conserves_total_weight(self):
        pos = np.array([[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]])
        s = KernelParticleSurface(pos, 1.0)
        s.deposit(np.array([0.05, 0.05]), 3.0)
        assert s.weights.sum() == pytest.approx(3.0, abs=1e-12)

    def test_closest_particle_gets_largest_share(self):
        pos = np.array([[0.0, 0.0], [0.4, 0.0], [0.8, 0.0]])
        s = KernelParticleSurface(pos, 1.0)
        s.deposit(np.array([0.0, 0.0]), 1.0)   # exactly on particle 0
        assert s.weights[0] > s.weights[1] > s.weights[2]

    def test_void_deposit_goes_to_nearest(self):
        # No particle within h of the deposit: all weight to the nearest.
        h = 0.5
        pos = np.array([[0.0, 0.0], [5.0, 0.0]])
        s = KernelParticleSurface(pos, h)
        s.deposit(np.array([1.0, 0.0]), 2.0)   # 1.0 > h from both
        assert s.weights[0] == pytest.approx(2.0)
        assert s.weights[1] == 0.0
        assert s.weights.sum() == pytest.approx(2.0)

    @given(st.data())
    @settings(max_examples=80)
    def test_scatter_conservation_hypothesis(self, data):
        N = data.draw(st.integers(min_value=2, max_value=10))
        h = data.draw(st.floats(0.3, 2.0, allow_nan=False, allow_infinity=False))
        raw_pos = data.draw(
            st.lists(
                st.tuples(
                    st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
                    st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
                ),
                min_size=N, max_size=N,
            )
        )
        D = data.draw(st.floats(0.1, 5.0, allow_nan=False, allow_infinity=False))
        s = KernelParticleSurface(np.array(raw_pos), h)
        s.deposit(np.array([0.0, 0.0]), D)
        assert s.weights.sum() == pytest.approx(D, rel=1e-9, abs=1e-12)

    @given(st.integers(min_value=1, max_value=30))
    @settings(max_examples=30)
    def test_n_max_invariant_many_deposits(self, n_deposits):
        N = 6
        pos = np.random.default_rng(7).uniform(-1, 1, (N, 2))
        s = KernelParticleSurface(pos, 0.5)
        for k in range(n_deposits):
            pt = np.array([k * 0.01 % 1.0, 0.0])
            s.deposit(pt, float(k) * 0.1)
        assert s.N_max == N
        assert len(s.positions) == N
        assert len(s.weights) == N


# ---------------------------------------------------------------------------
# TestMonitorSplitMerge

class TestMonitorSplitMerge:
    def test_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(3)
        pos = rng.uniform(-0.3, 0.3, (6, 2))
        w = rng.uniform(0.5, 2.0, 6)
        s = _make_surface(pos, 1.0, w)
        eps = 1e-6
        for i in range(6):
            ci = s.positions[i]
            gx = (s.evaluate(ci + np.array([eps, 0.0]))
                  - s.evaluate(ci - np.array([eps, 0.0]))) / (2 * eps)
            gy = (s.evaluate(ci + np.array([0.0, eps]))
                  - s.evaluate(ci - np.array([0.0, eps]))) / (2 * eps)
            g = s.gradient(i)
            assert g[0] == pytest.approx(gx, abs=1e-4)
            assert g[1] == pytest.approx(gy, abs=1e-4)

    def test_monitor_zero_for_isolated_particle(self):
        pos = np.array([[0.0, 0.0], [10.0, 0.0]])
        s = _make_surface(pos, 1.0, np.array([2.0, 2.0]))
        assert s.monitor(0) == pytest.approx(0.0, abs=1e-12)
        assert s.monitor(1) == pytest.approx(0.0, abs=1e-12)

    def test_monitor_positive_at_feature(self):
        pos = np.array([[0.0, 0.0], [0.3, 0.0]])
        s = _make_surface(pos, 1.0, np.array([1.0, 5.0]))
        assert s.monitor(0) > 0.0

    def test_merge_coincident_preserves_field_exactly(self):
        pos = np.array([[0.0, 0.0], [0.0, 0.0], [0.5, 0.5]])
        s = _make_surface(pos, 1.0, np.array([1.5, 2.5, 1.0]))
        pts = [np.array([x, y])
               for x in np.linspace(-1, 1, 15)
               for y in np.linspace(-1, 1, 15)]
        before = np.array([s.evaluate(p) for p in pts])
        s.merge(0, 1)
        after = np.array([s.evaluate(p) for p in pts])
        assert np.allclose(before, after, atol=1e-12)

    def test_merge_nearby_bounded_field_change(self):
        pos = np.array([[0.0, 0.0], [0.1, 0.0]])
        s = _make_surface(pos, 1.0, np.array([2.0, 2.0]))
        pts = [np.array([x, y])
               for x in np.linspace(-1, 1, 21)
               for y in np.linspace(-1, 1, 21)]
        before = np.array([s.evaluate(p) for p in pts])
        s.merge(0, 1)
        after = np.array([s.evaluate(p) for p in pts])
        assert np.max(np.abs(after - before)) < 0.05 * float(before.max())

    @given(st.data())
    @settings(max_examples=60)
    def test_merge_conserves_mass_and_com(self, data):
        N = data.draw(st.integers(3, 8))
        h = data.draw(st.floats(0.3, 2.0, allow_nan=False, allow_infinity=False))
        pos = np.array(data.draw(st.lists(
            st.tuples(
                st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
                st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
            ),
            min_size=N, max_size=N)))
        w = np.array(data.draw(st.lists(
            st.floats(0.1, 5.0, allow_nan=False, allow_infinity=False),
            min_size=N, max_size=N)))
        s = _make_surface(pos, h, w)
        mass0 = s.weights.sum()
        com0 = (s.weights[:, None] * s.positions).sum(axis=0)
        s.merge(0, 1)
        assert s.weights.sum() == pytest.approx(mass0, rel=1e-12, abs=1e-12)
        com1 = (s.weights[:, None] * s.positions).sum(axis=0)
        assert com1[0] == pytest.approx(com0[0], abs=1e-9)
        assert com1[1] == pytest.approx(com0[1], abs=1e-9)

    @given(st.data())
    @settings(max_examples=60)
    def test_split_conserves_mass_and_com(self, data):
        N = data.draw(st.integers(3, 8))
        h = data.draw(st.floats(0.3, 2.0, allow_nan=False, allow_infinity=False))
        pos = np.array(data.draw(st.lists(
            st.tuples(
                st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
                st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
            ),
            min_size=N, max_size=N)))
        w = np.array(data.draw(st.lists(
            st.floats(0.1, 5.0, allow_nan=False, allow_infinity=False),
            min_size=N, max_size=N)))
        free = 1
        w[free] = 0.0
        s = _make_surface(pos, h, w)
        mass0 = s.weights.sum()
        com0 = (s.weights[:, None] * s.positions).sum(axis=0)
        s.split(0, free, np.array([1.0, 0.5]))
        assert s.weights.sum() == pytest.approx(mass0, rel=1e-12, abs=1e-12)
        com1 = (s.weights[:, None] * s.positions).sum(axis=0)
        assert com1[0] == pytest.approx(com0[0], abs=1e-9)
        assert com1[1] == pytest.approx(com0[1], abs=1e-9)


# ---------------------------------------------------------------------------
# TestMigrate

def _feature_surface():
    # A crowded flat cluster (low deficit) plus a sparse gradient feature (high
    # deficit) far away.
    pos = np.array([
        [0.00, 0.00], [0.05, 0.00], [0.00, 0.05], [0.05, 0.05], [0.025, 0.025],
        [3.00, 0.00], [3.30, 0.00],
    ])
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0])
    return _make_surface(pos, 0.5, w)


class TestMigrate:
    def test_noop_on_flat(self):
        # Isolated particles: no neighbors, so monitor and deficit are zero.
        pos = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
        s = _make_surface(pos, 1.0, np.full(4, 2.0))
        assert s.migrate() == 0

    def test_conserves_total_weight(self):
        s = _feature_surface()
        w0 = s.weights.sum()
        s.migrate()
        assert s.weights.sum() == pytest.approx(w0, rel=1e-12, abs=1e-12)

    def test_no_refill_leaves_reserve_empty(self):
        # The GPU path migrates with refill=False, so no free slots are created.
        s = _feature_surface()
        w0 = s.weights.sum()
        assert s.reserve_size == 0
        s.migrate(refill=False)
        assert s.reserve_size == 0
        assert s.weights.sum() == pytest.approx(w0, rel=1e-12, abs=1e-12)

    def test_conserves_center_of_mass(self):
        s = _feature_surface()
        com0 = (s.weights[:, None] * s.positions).sum(axis=0)
        s.migrate()
        com1 = (s.weights[:, None] * s.positions).sum(axis=0)
        assert com1[0] == pytest.approx(com0[0], abs=1e-9)
        assert com1[1] == pytest.approx(com0[1], abs=1e-9)

    def test_moves_into_feature(self):
        s = _feature_surface()
        target = np.array([3.15, 0.0])
        near_before = int(np.sum(np.linalg.norm(s.positions - target, axis=1) < 0.6))
        moves = s.migrate()
        assert moves >= 1
        near_after = int(np.sum(np.linalg.norm(s.positions - target, axis=1) < 0.6))
        assert near_after > near_before

    def test_sets_cooldown(self):
        s = _feature_surface()
        assert s.migrate() >= 1
        assert np.any(s._cooldown > 0)


# ---------------------------------------------------------------------------
# TestReserve

class TestReserve:
    def test_void_deposit_uses_reserve(self):
        pos = np.array([[0.0, 0.0], [5.0, 0.0]])
        s = _make_surface(pos, 0.5, np.array([1.0, 0.0]))
        # Park slot 1 as a reserve particle.
        s._remove_from_hash(1)
        s._weights[1] = 0.0
        s._free.add(1)
        assert s.reserve_size == 1
        s.deposit(np.array([2.0, 2.0]), 3.0)   # void, far from particle 0
        assert s.reserve_size == 0
        assert s.evaluate(np.array([2.0, 2.0])) > 0.0
        assert s.weights.sum() == pytest.approx(1.0 + 3.0)

    def test_void_deposit_empty_reserve_fallback(self):
        pos = np.array([[0.0, 0.0], [5.0, 0.0]])
        s = _make_surface(pos, 0.5, np.zeros(2))
        assert s.reserve_size == 0
        s.deposit(np.array([1.0, 0.0]), 2.0)   # void, but reserve empty
        assert s.weights[0] == pytest.approx(2.0)   # nearest active gets it
        assert s.weights.sum() == pytest.approx(2.0)

    def test_migration_refills_reserve(self):
        rng = np.random.default_rng(9)
        pos = rng.uniform(0.0, 1.0, (40, 2))
        s = _make_surface(pos, 0.3, np.zeros(40))
        for _ in range(100):
            s.deposit(np.array([0.5, 0.5]), 1.0)
        q = s._q_target
        assert q >= 1
        assert s.reserve_size == 0
        s.migrate()
        assert s.reserve_size == q

    def test_weight_conserved_through_void_and_migration(self):
        rng = np.random.default_rng(11)
        pos = rng.uniform(0.0, 1.0, (30, 2))
        s = _make_surface(pos, 0.3, np.zeros(30))
        total = 0.0
        for _ in range(50):
            pt = rng.uniform(-0.5, 1.5, 2)   # some land in voids
            s.deposit(pt, 0.5)
            total += 0.5
        s.migrate()
        assert s.weights.sum() == pytest.approx(total, rel=1e-9)


# ---------------------------------------------------------------------------
# TestSnapshot

class TestSnapshot:
    def test_snapshot_initial_weights_zero(self):
        pos = np.array([[0.0, 0.0], [1.0, 0.0]])
        s = KernelParticleSurface(pos, 0.5)
        _, w, _ = s.snapshot()
        np.testing.assert_array_equal(w, [0.0, 0.0])

    def test_snapshot_positions_are_copies(self):
        pos = np.array([[0.0, 0.0], [1.0, 0.0]])
        s = KernelParticleSurface(pos, 0.5)
        snap_pos, _, _ = s.snapshot()
        snap_pos[0, 0] = 999.0  # modify the snapshot
        assert s.positions[0, 0] != 999.0  # surface unchanged

    def test_snapshot_weights_are_copies(self):
        pos = np.array([[0.0, 0.0]])
        s = KernelParticleSurface(pos, 1.0)
        _, snap_w, _ = s.snapshot()
        snap_w[0] = 999.0
        assert s.weights[0] != 999.0

    def test_snapshot_h_matches(self):
        s = KernelParticleSurface(np.zeros((2, 2)), 0.37)
        _, _, h = s.snapshot()
        assert h == pytest.approx(0.37)

    def test_snapshot_not_affected_by_subsequent_deposit(self):
        pos = np.array([[0.0, 0.0], [3.0, 0.0]])
        s = KernelParticleSurface(pos, 0.5)
        snap_pos, snap_w, _ = s.snapshot()
        original_snap_pos = snap_pos.copy()
        original_snap_w = snap_w.copy()

        s.deposit(np.array([0.0, 0.0]), 5.0)

        np.testing.assert_array_equal(snap_pos, original_snap_pos)
        np.testing.assert_array_equal(snap_w, original_snap_w)


# ---------------------------------------------------------------------------
# TestSpatialHash

class TestSpatialHash:
    def test_particle_found_within_support(self):
        h = 1.0
        pos = np.array([[0.0, 0.0]])
        s = _make_surface(pos, h, np.array([1.0]))
        # Query at (0.9, 0.0): within h of particle 0
        v = s.evaluate(np.array([0.9, 0.0]))
        assert v > 0.0

    def test_particle_not_found_outside_support(self):
        h = 0.5
        pos = np.array([[0.0, 0.0]])
        s = _make_surface(pos, h, np.array([1.0]))
        # Query at (0.6, 0.0): outside h of particle 0
        v = s.evaluate(np.array([0.6, 0.0]))
        assert v == 0.0

    def test_hash_handles_negative_coordinates(self):
        h = 0.5
        pos = np.array([[-0.3, -0.3]])
        s = _make_surface(pos, h, np.array([1.0]))
        v = s.evaluate(np.array([-0.3, -0.3]))
        assert v > 0.0

    def test_all_in_support_found(self):
        """No false negatives: all particles within h of query are found."""
        h = 1.0
        rng = np.random.default_rng(17)
        # 20 particles uniformly in [-0.3, 0.3]^2
        pos = rng.uniform(-0.3, 0.3, (20, 2))
        w = np.ones(20)
        s = _make_surface(pos, h, w)
        query = np.array([0.0, 0.0])
        # Hash result
        v_hash = s.evaluate(query)
        # Brute force
        v_brute = _brute_eval(pos, w, h, query)
        assert v_hash == pytest.approx(v_brute, rel=1e-10)
