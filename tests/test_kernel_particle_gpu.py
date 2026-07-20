"""
Tests for GPU kernel particle evaluation (Step D2).

Oracle: KernelParticleSurface.evaluate / evaluate_batch (CPU float64).
GPU: evaluate_device via evaluate_batch_kernel (float32 positions/weights).

Tolerance: float32 roundtrip introduces O(1e-6) relative error per particle;
for N_max=32 particles the accumulated error is bounded by ~3e-4 * max(V).
"""
import math
import numpy as np
import pytest

from hifuku.kernel_particle import (
    KernelParticleSurface,
    build_particle_hash,
    _next_pow2,
    _HASH_EMPTY,
)


def _cuda_available():
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


def _make_surface(rng, N_max=32, h=0.3, scale=1.0):
    """Random particle surface for testing."""
    positions = rng.uniform(-0.2, 1.2, size=(N_max, 2)).astype(np.float64)
    weights = rng.exponential(scale=scale, size=N_max).astype(np.float64)
    surf = KernelParticleSurface(positions, h)
    surf._weights[:] = weights
    return surf


def _gpu_eval_batch(surf, queries):
    """Evaluate surf on queries using the GPU kernel; return float64 array."""
    from numba import cuda
    from hifuku.kernel_particle import build_particle_hash, evaluate_batch_kernel

    pos_f32 = surf.positions.astype(np.float32)
    wt_f32 = surf.weights.astype(np.float32)
    h = np.float32(surf.h)
    C = np.float32(40.0 / (7.0 * math.pi * surf.h ** 2))
    q_f32 = queries.astype(np.float32)

    s_idx, h_ix, h_iy, h_start, h_count = build_particle_hash(pos_f32, float(h))
    N_hash = len(h_ix)

    d_pos = cuda.to_device(pos_f32)
    d_wt = cuda.to_device(wt_f32)
    d_h = cuda.to_device(np.array([h], dtype=np.float32))
    d_C = cuda.to_device(np.array([C], dtype=np.float32))
    d_q = cuda.to_device(q_f32)
    d_sidx = cuda.to_device(s_idx)
    d_hix = cuda.to_device(h_ix)
    d_hiy = cuda.to_device(h_iy)
    d_hstart = cuda.to_device(h_start)
    d_hcount = cuda.to_device(h_count)
    d_nhash = cuda.to_device(np.array([N_hash], dtype=np.int32))
    d_out = cuda.to_device(np.zeros(len(queries), dtype=np.float64))

    n_q = len(queries)
    threads = 128
    blocks = (n_q + threads - 1) // threads
    evaluate_batch_kernel[blocks, threads](
        d_q, d_pos, d_wt, d_h, d_C, d_sidx, d_hix, d_hiy, d_hstart, d_hcount,
        d_nhash, d_out,
    )
    return d_out.copy_to_host()


# ---------------------------------------------------------------------------

class TestNextPow2:
    def test_powers_of_two(self):
        for k in range(1, 12):
            assert _next_pow2(1 << k) == (1 << k)

    def test_non_powers(self):
        assert _next_pow2(3) == 4
        assert _next_pow2(5) == 8
        assert _next_pow2(257) == 512


class TestBuildParticleHash:
    def test_hash_size_derived_from_n_max(self):
        pos = np.zeros((100, 2), dtype=np.float32)
        _, h_ix, *_ = build_particle_hash(pos, 0.3)
        assert len(h_ix) == _next_pow2(2 * 100)

    def test_hash_size_power_of_two(self):
        for n in (1, 50, 128, 200, 256):
            pos = np.zeros((n, 2), dtype=np.float32)
            _, h_ix, *_ = build_particle_hash(pos, 0.3)
            size = len(h_ix)
            assert size & (size - 1) == 0, f"not a power of 2: {size}"

    def test_sorted_idx_is_permutation(self):
        rng = np.random.default_rng(7)
        pos = rng.uniform(0, 1, size=(32, 2)).astype(np.float32)
        s_idx, *_ = build_particle_hash(pos, 0.3)
        assert sorted(s_idx) == list(range(32))

    def test_hash_count_sums_to_n_max(self):
        rng = np.random.default_rng(8)
        pos = rng.uniform(0, 1, size=(64, 2)).astype(np.float32)
        _, h_ix, _, _, h_count = build_particle_hash(pos, 0.2)
        occupied = h_count[h_ix != _HASH_EMPTY]
        assert int(occupied.sum()) == 64

    def test_empty_slots_have_count_zero(self):
        pos = np.zeros((8, 2), dtype=np.float32)
        _, h_ix, _, _, h_count = build_particle_hash(pos, 0.3)
        assert (h_count[h_ix == _HASH_EMPTY] == 0).all()

    def test_start_plus_count_in_bounds(self):
        rng = np.random.default_rng(9)
        pos = rng.uniform(0, 1, size=(32, 2)).astype(np.float32)
        s_idx, h_ix, _, h_start, h_count = build_particle_hash(pos, 0.2)
        for slot in range(len(h_ix)):
            if h_ix[slot] != _HASH_EMPTY:
                end = int(h_start[slot]) + int(h_count[slot])
                assert end <= len(s_idx)

    def test_n_max_one(self):
        pos = np.array([[0.5, 0.5]], dtype=np.float32)
        s_idx, h_ix, _, h_start, h_count = build_particle_hash(pos, 0.3)
        assert s_idx[0] == 0
        occupied = h_count[h_ix != _HASH_EMPTY]
        assert occupied.sum() == 1


class TestEvaluateDeviceZero:
    def setup_method(self):
        if not _cuda_available():
            pytest.skip("CUDA not available")

    def test_zero_weights_gives_zero(self):
        pos = np.array([[0.0, 0.0], [0.5, 0.5]], dtype=np.float32)
        surf = KernelParticleSurface(pos.astype(np.float64), h=0.3)
        queries = np.array([[0.1, 0.1], [0.6, 0.6]], dtype=np.float32)
        gpu = _gpu_eval_batch(surf, queries)
        assert np.allclose(gpu, 0.0)

    def test_out_of_support_gives_zero(self):
        pos = np.array([[0.0, 0.0]], dtype=np.float32)
        surf = KernelParticleSurface(pos.astype(np.float64), h=0.2)
        surf._weights[0] = 1.0
        # Query far from the only particle
        queries = np.array([[1.0, 1.0]], dtype=np.float32)
        gpu = _gpu_eval_batch(surf, queries)
        assert gpu[0] == pytest.approx(0.0, abs=1e-12)


class TestEvaluateDeviceOracle:
    def setup_method(self):
        if not _cuda_available():
            pytest.skip("CUDA not available")

    def test_single_particle_at_origin(self):
        pos = np.array([[0.0, 0.0]], dtype=np.float32)
        h = 0.5
        surf = KernelParticleSurface(pos.astype(np.float64), h=h)
        surf._weights[0] = 2.0
        queries = np.array([[0.0, 0.0], [0.1, 0.0], [0.4, 0.0]], dtype=np.float32)
        cpu = surf.evaluate_batch(queries.astype(np.float64))
        gpu = _gpu_eval_batch(surf, queries)
        assert np.allclose(gpu, cpu, rtol=2e-4, atol=1e-8)

    def test_random_particles_match_cpu(self):
        rng = np.random.default_rng(42)
        surf = _make_surface(rng, N_max=32, h=0.3)
        queries = rng.uniform(-0.1, 1.1, size=(20, 2)).astype(np.float32)
        cpu = surf.evaluate_batch(queries.astype(np.float64))
        gpu = _gpu_eval_batch(surf, queries)
        assert np.allclose(gpu, cpu, rtol=2e-4, atol=1e-8)

    def test_larger_particle_set(self):
        rng = np.random.default_rng(77)
        surf = _make_surface(rng, N_max=128, h=0.25)
        queries = rng.uniform(0, 1, size=(50, 2)).astype(np.float32)
        cpu = surf.evaluate_batch(queries.astype(np.float64))
        gpu = _gpu_eval_batch(surf, queries)
        assert np.allclose(gpu, cpu, rtol=3e-4, atol=1e-7)

    def test_default_n_particles(self):
        from hifuku.constants import DEFAULT_N_PARTICLES
        rng = np.random.default_rng(13)
        surf = _make_surface(rng, N_max=DEFAULT_N_PARTICLES, h=0.2)
        queries = rng.uniform(-0.2, 1.2, size=(64, 2)).astype(np.float32)
        cpu = surf.evaluate_batch(queries.astype(np.float64))
        gpu = _gpu_eval_batch(surf, queries)
        assert np.allclose(gpu, cpu, rtol=3e-4, atol=1e-7)

    def test_query_outside_triangle(self):
        # Negative barycentric coordinates (outside triangle) should still work
        rng = np.random.default_rng(55)
        surf = _make_surface(rng, N_max=32, h=0.3)
        queries = np.array([[-0.5, -0.5], [1.5, 1.5], [-0.1, 0.5]], dtype=np.float32)
        cpu = surf.evaluate_batch(queries.astype(np.float64))
        gpu = _gpu_eval_batch(surf, queries)
        assert np.allclose(gpu, cpu, rtol=2e-4, atol=1e-8)

    def test_values_are_non_negative(self):
        rng = np.random.default_rng(99)
        surf = _make_surface(rng, N_max=64, h=0.3, scale=1.0)
        queries = rng.uniform(0, 1, size=(30, 2)).astype(np.float32)
        gpu = _gpu_eval_batch(surf, queries)
        assert (gpu >= -1e-10).all()

    def test_hash_consistent_across_n_max(self):
        # Verify that n_max=16,32,64,256 all give correct results
        rng = np.random.default_rng(101)
        for n in (16, 32, 64, 256):
            surf = _make_surface(rng, N_max=n, h=0.3)
            q = rng.uniform(0, 1, size=(10, 2)).astype(np.float32)
            cpu = surf.evaluate_batch(q.astype(np.float64))
            gpu = _gpu_eval_batch(surf, q)
            assert np.allclose(gpu, cpu, rtol=3e-4, atol=1e-7), f"N_max={n} failed"
