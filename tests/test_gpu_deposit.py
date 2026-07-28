"""GPU deposit parity and the bump-pointer reserve queue (Steps E1, E2)."""

import math

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA not available")

from hifuku.kernel_particle import KernelParticleSurface


def _cpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T):
    """Run the CPU scatter deposit (empty reserve -> voids go to nearest)."""
    cpu = KernelParticleSurface(pos.copy(), h)
    M, K = dep1.shape
    for m in range(M):
        for k in range(K):
            weight = w * math.exp(-v_now[m, k] / delta_T)
            cpu.deposit(np.array([dep1[m, k], dep2[m, k]]), weight)
    return cpu.weights.copy()


def _gpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T, A_start=None):
    """Run the two-kernel GPU deposit; return (weights, positions, A_end)."""
    from hifuku.gpu_surface import _deposit_norm_yank_2d, deposit_scatter_2d

    N = pos.shape[0]
    M, K = dep1.shape
    if A_start is None:
        A_start = N
    d_pos = cuda.to_device(pos.astype(np.float32))
    d_wts = cuda.to_device(np.zeros(N, dtype=np.float32))
    d_sp = cuda.to_device(np.zeros((1, N, 2), dtype=np.float32))
    d_sw = cuda.to_device(np.zeros((1, N), dtype=np.float32))
    d_l1 = cuda.to_device(np.ascontiguousarray(dep1, dtype=np.float64))
    d_l2 = cuda.to_device(np.ascontiguousarray(dep2, dtype=np.float64))
    d_vn = cuda.to_device(np.ascontiguousarray(v_now, dtype=np.float64))
    d_norm = cuda.device_array(M * K, dtype=np.float64)
    d_tgt = cuda.device_array(M * K, dtype=np.int32)
    d_active = cuda.to_device(np.array([A_start], dtype=np.int32))
    block = 128
    grid = (M * K + block - 1) // block
    _deposit_norm_yank_2d[grid, block](
        d_pos, d_l1, d_l2, np.float32(h), np.int32(A_start), d_active,
        d_tgt, d_norm, np.int32(N), np.int32(M), np.int32(K),
    )
    deposit_scatter_2d[N, block](
        d_pos, d_wts, d_sp, d_sw, np.int32(0),
        d_l1, d_l2, d_vn, np.float32(h), np.float64(w), np.float64(delta_T),
        d_norm, d_tgt, np.int32(A_start), np.int32(N), np.int32(M), np.int32(K),
    )
    return (d_wts.copy_to_host(), d_pos.copy_to_host(),
            int(d_active.copy_to_host()[0]))


@cuda_required
def test_gpu_deposit_matches_cpu():
    # With no reserve (A_start = N), voids fall back to nearest as on the CPU.
    rng = np.random.default_rng(0)
    N, h, M, K = 64, 0.15, 4, 20
    pos = rng.uniform(0.0, 1.0, (N, 2))
    dep1 = rng.uniform(-0.05, 1.05, (M, K))
    dep2 = rng.uniform(-0.05, 1.05, (M, K))
    v_now = rng.uniform(0.0, 2.0, (M, K))
    w, delta_T = 1.0, 4.0

    cpu_wts = _cpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T)
    gpu_wts, gpu_pos, _ = _gpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T)

    assert np.allclose(gpu_wts, cpu_wts, rtol=2e-3, atol=2e-4)
    assert np.allclose(gpu_pos, pos.astype(np.float32), atol=1e-6)


@cuda_required
def test_gpu_deposit_conserves_total_weight():
    rng = np.random.default_rng(1)
    N, h, M, K = 48, 0.2, 3, 15
    pos = rng.uniform(0.0, 1.0, (N, 2))
    dep1 = rng.uniform(0.0, 1.0, (M, K))
    dep2 = rng.uniform(0.0, 1.0, (M, K))
    v_now = rng.uniform(0.0, 1.0, (M, K))
    w, delta_T = 1.0, 4.0

    expected = float(np.sum(w * np.exp(-v_now / delta_T)))
    gpu_wts, _, _ = _gpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T)
    assert float(gpu_wts.sum()) == pytest.approx(expected, rel=1e-3)


@cuda_required
def test_gpu_empty_reserve_falls_back_to_nearest():
    # A_start = N: no reserve, so a void deposit lands on the nearest active.
    pos = np.array([[0.0, 0.0], [5.0, 5.0]])
    gpu_wts, newpos, A_end = _gpu_deposit(
        pos, 0.2, np.array([[1.0]]), np.array([[1.0]]),
        np.array([[0.0]]), 3.0, 4.0, A_start=2,
    )
    # The counter over-increments on an exhausted reserve; the loop clamps it.
    assert gpu_wts[0] == pytest.approx(3.0, rel=1e-4)  # nearest gets it
    assert gpu_wts[1] == pytest.approx(0.0, abs=1e-5)
    assert np.allclose(newpos, pos.astype(np.float32), atol=1e-6)  # no placement


@cuda_required
def test_gpu_void_yanks_reserve_particle():
    # Two active particles, two reserve slots.  A void deposit yanks one.
    pos = np.array([[0.0, 0.0], [0.1, 0.0], [9.0, 9.0], [9.0, 9.0]])
    dep1 = np.array([[5.0]])
    dep2 = np.array([[5.0]])
    gpu_wts, newpos, A_end = _gpu_deposit(
        pos, 0.2, dep1, dep2, np.array([[0.0]]), 3.0, 4.0, A_start=2,
    )
    assert A_end == 3                                  # one reserve slot consumed
    assert gpu_wts[2] == pytest.approx(3.0, rel=1e-4)  # yanked slot holds the weight
    assert newpos[2, 0] == pytest.approx(5.0, abs=1e-5)  # placed at the deposit point
    assert newpos[2, 1] == pytest.approx(5.0, abs=1e-5)
    assert gpu_wts[0] == pytest.approx(0.0, abs=1e-6)  # active particles untouched


@cuda_required
def test_gpu_reserve_conserves_with_voids():
    rng = np.random.default_rng(5)
    N, h, M, K = 64, 0.1, 4, 20
    pos = rng.uniform(0.0, 0.4, (N, 2))       # active cluster in a corner
    dep1 = rng.uniform(0.0, 1.0, (M, K))      # many deposits land in the void
    dep2 = rng.uniform(0.0, 1.0, (M, K))
    v_now = rng.uniform(0.0, 1.0, (M, K))
    w, delta_T = 1.0, 4.0
    A_start = 32                              # half active, half reserve

    expected = float(np.sum(w * np.exp(-v_now / delta_T)))
    gpu_wts, _, A_end = _gpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T, A_start=A_start)
    assert float(gpu_wts.sum()) == pytest.approx(expected, rel=1e-3)  # conserved
    assert A_end >= A_start                    # some reserve consumed by voids
