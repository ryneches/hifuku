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

    def _prepare(self, M, n_nodes, seed=0):
        """The kernel and its arguments, uploaded and ready to launch."""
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
        return kernel, args, d_P, edge_len, (U, eigvals, inv_sqrt_pi, sqrt_pi)

    def _run(self, M, n_nodes, seed=0):
        kernel, args, d_P, edge_len, model = self._prepare(M, n_nodes, seed)
        kernel[M, 128](*args)
        cuda.synchronize()
        return d_P.copy_to_host(), edge_len, model

    @staticmethod
    def _fastest_launch(kernel, args, M, threads, repeats=5):
        """Shortest of several launches, in seconds.

        The shortest and not the mean: another test sharing the device can only
        add to a launch, never take away, so the quickest of a handful is the
        closest reading of what the launch costs on its own.  The suite runs its
        workers in parallel over one device, so a mean here reads whatever else
        happened to be running.
        """
        kernel[M, threads](*args)          # compile, and warm the caches
        cuda.synchronize()
        best = float("inf")
        for _ in range(repeats):
            start = time.perf_counter()
            kernel[M, threads](*args)
            cuda.synchronize()
            best = min(best, time.perf_counter() - start)
        return best

    @pytest.mark.nested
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

    @pytest.mark.bench
    def test_the_block_shares_the_work(self):
        """Launched with one thread a block, the same kernel is the regression.

        The claim is that the nodes are strided over the block rather than left
        to thread zero.  Launching this kernel with a block of one is exactly
        what it would cost if they were not, on the same data and the same
        device, so the two readings are compared with each other rather than
        with a stopwatch bound.

        A bound in seconds cannot separate the two here.  Measured on an NVIDIA
        GB10 the block takes 1.2 ms against 142 ms for the single thread, and
        the suite runs its workers in parallel over one device, so a wait of a
        few hundred milliseconds on a busy device swamps the quantity being
        measured.  A ratio does not care: whatever the device is doing besides
        this, it is doing it to both launches.
        """
        M, n_nodes = 8, 255
        kernel, args, _d_P, _edge, _model = self._prepare(M, n_nodes)
        shared = self._fastest_launch(kernel, args, M, threads=128)
        alone = self._fastest_launch(kernel, args, M, threads=1)
        assert shared * 10 < alone, (
            f"a block of 128 took {1000 * shared:.2f} ms against "
            f"{1000 * alone:.2f} ms for a block of one, a speedup of only "
            f"{alone / shared:.1f}; the nodes are not being shared out")

    def test_sharing_the_work_changes_no_matrix(self):
        """Striding the nodes over the block is a rearrangement, not a method.

        Each node's matrix is computed by whichever thread reaches it, and no
        thread reads another's, so the block writes what one thread would write.
        """
        M, n_nodes = 8, 255
        kernel, args, d_P, _edge, _model = self._prepare(M, n_nodes)
        kernel[M, 128](*args)
        cuda.synchronize()
        shared = d_P.copy_to_host()

        kernel, args, d_P, _edge, _model = self._prepare(M, n_nodes)
        kernel[M, 1](*args)
        cuda.synchronize()
        alone = d_P.copy_to_host()

        assert np.array_equal(shared, alone)
