"""GPU deposit parity against the CPU KernelParticleSurface (Step E1)."""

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
    """Run the CPU scatter deposit for every event; return final weights."""
    cpu = KernelParticleSurface(pos.copy(), h)
    M, K = dep1.shape
    for m in range(M):
        for k in range(K):
            weight = w * math.exp(-v_now[m, k] / delta_T)
            cpu.deposit(np.array([dep1[m, k], dep2[m, k]]), weight)
    return cpu.weights.copy()


def _gpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T):
    """Run the two-pass GPU deposit; return final weights."""
    from hifuku.gpu_surface import _deposit_norm_2d, deposit_scatter_2d

    N = pos.shape[0]
    M, K = dep1.shape
    d_pos = cuda.to_device(pos.astype(np.float32))
    d_wts = cuda.to_device(np.zeros(N, dtype=np.float32))
    d_snap_pos = cuda.to_device(np.zeros((1, N, 2), dtype=np.float32))
    d_snap_wts = cuda.to_device(np.zeros((1, N), dtype=np.float32))
    d_l1 = cuda.to_device(np.ascontiguousarray(dep1, dtype=np.float64))
    d_l2 = cuda.to_device(np.ascontiguousarray(dep2, dtype=np.float64))
    d_vn = cuda.to_device(np.ascontiguousarray(v_now, dtype=np.float64))
    d_norm = cuda.device_array(M * K, dtype=np.float64)
    d_near = cuda.device_array(M * K, dtype=np.int32)
    block = 128
    grid = (M * K + block - 1) // block
    _deposit_norm_2d[grid, block](
        d_pos, d_l1, d_l2, np.float32(h), d_norm, d_near,
        np.int32(N), np.int32(M), np.int32(K),
    )
    deposit_scatter_2d[N, block](
        d_pos, d_wts, d_snap_pos, d_snap_wts, np.int32(0),
        d_l1, d_l2, d_vn, np.float32(h), np.float64(w), np.float64(delta_T),
        d_norm, d_near, np.int32(N), np.int32(M), np.int32(K),
    )
    return d_wts.copy_to_host(), d_pos.copy_to_host()


@cuda_required
def test_gpu_deposit_matches_cpu():
    rng = np.random.default_rng(0)
    N, h, M, K = 64, 0.15, 4, 20
    pos = rng.uniform(0.0, 1.0, (N, 2))
    dep1 = rng.uniform(-0.05, 1.05, (M, K))
    dep2 = rng.uniform(-0.05, 1.05, (M, K))
    v_now = rng.uniform(0.0, 2.0, (M, K))
    w, delta_T = 1.0, 4.0

    cpu_wts = _cpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T)
    gpu_wts, gpu_pos = _gpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T)

    assert np.allclose(gpu_wts, cpu_wts, rtol=2e-3, atol=2e-4)
    # Deposit does not move particles.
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
    gpu_wts, _ = _gpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T)
    assert float(gpu_wts.sum()) == pytest.approx(expected, rel=1e-3)


@cuda_required
def test_gpu_void_deposit_goes_to_nearest():
    # Two particles far apart; a deposit in the void nearer particle 0.
    pos = np.array([[0.0, 0.0], [5.0, 5.0]])
    h = 0.2
    dep1 = np.array([[1.0]])      # distance 1.41 from p0, far from h
    dep2 = np.array([[1.0]])
    v_now = np.array([[0.0]])
    w, delta_T = 3.0, 4.0

    gpu_wts, _ = _gpu_deposit(pos, h, dep1, dep2, v_now, w, delta_T)
    assert gpu_wts[0] == pytest.approx(3.0, rel=1e-4)   # nearest gets it all
    assert gpu_wts[1] == pytest.approx(0.0, abs=1e-5)
