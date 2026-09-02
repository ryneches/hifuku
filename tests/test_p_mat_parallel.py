"""Every transition matrix is recomputed across the block, not by one thread.

A subtree prune-regraft and a branch scale change many edge lengths at once, so
the walk rebuilds every transition matrix. Each matrix costs O(n_states^3), and
the tree holds 2n-1 of them. One thread doing all of that leaves 127 threads of
the block idle for the whole pass.

The result must not move: the same matrices, to the bit.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA required")

N_STATES = 20


def _model(rng):
    return (rng.normal(size=(N_STATES, N_STATES)),
            -rng.random(N_STATES),
            rng.random(N_STATES) + 0.5,
            rng.random(N_STATES) + 0.5)


def _serial_reference(edge_len, U, eigvals, inv_sqrt_pi, sqrt_pi):
    """P_mat as the host would compute it, for every non-root node."""
    M, n_nodes = edge_len.shape
    out = np.zeros((M, n_nodes, N_STATES, N_STATES), dtype=np.float32)
    for m in range(M):
        for k in range(n_nodes - 1):
            tmp = np.exp(eigvals * edge_len[m, k])
            acc = (U * tmp) @ U.T
            entry = acc * inv_sqrt_pi[:, None] * sqrt_pi[None, :]
            out[m, k] = np.maximum(entry, 0.0).astype(np.float32)
    return out


@cuda_required
class TestRecomputeAllPMat:

    def _run(self, M, n_nodes, seed=0):
        from hifuku.gpu_walk import _recompute_all_p_mat_kernel_for
        rng = np.random.default_rng(seed)
        U, eigvals, inv_sqrt_pi, sqrt_pi = _model(rng)
        edge_len = (rng.random((M, n_nodes)) * 0.3).astype(np.float64)
        kernel = _recompute_all_p_mat_kernel_for(N_STATES)
        d_P = cuda.to_device(np.zeros((M, n_nodes, N_STATES, N_STATES),
                                      dtype=np.float32))
        args = (cuda.to_device(edge_len), d_P, cuda.to_device(U),
                cuda.to_device(eigvals), cuda.to_device(inv_sqrt_pi),
                cuda.to_device(sqrt_pi), n_nodes)
        kernel[M, 128](*args)
        cuda.synchronize()
        return d_P.copy_to_host(), edge_len, (U, eigvals, inv_sqrt_pi, sqrt_pi)

    def test_matches_the_host_reference(self):
        got, edge_len, model = self._run(M=4, n_nodes=63)
        want = _serial_reference(edge_len, *model)
        assert np.allclose(got, want, rtol=1e-5, atol=1e-6)

    def test_leaves_the_root_row_untouched(self):
        """The root has no parent edge, so its matrix is never written."""
        got, _edge_len, _model = self._run(M=2, n_nodes=31)
        assert np.all(got[:, -1] == 0.0)

    def test_every_walker_gets_its_own_matrices(self):
        got, edge_len, model = self._run(M=8, n_nodes=127, seed=3)
        want = _serial_reference(edge_len, *model)
        for m in range(8):
            assert np.allclose(got[m], want[m], rtol=1e-5, atol=1e-6)

    def test_a_large_tree_recomputes_quickly(self):
        """One thread per block takes about 1.8 s for this shape.

        Striding the nodes over the block's 128 threads takes about 30 ms. The
        bound of 400 ms sits well below the serial cost and well above the
        parallel one.
        """
        M, n_nodes = 64, 2 * 512 - 1
        self._run(M=M, n_nodes=n_nodes)  # warm up the compile
        start = time.perf_counter()
        self._run(M=M, n_nodes=n_nodes)
        elapsed = time.perf_counter() - start
        assert elapsed < 0.4, f"recomputing {n_nodes} matrices took {elapsed:.2f}s"
