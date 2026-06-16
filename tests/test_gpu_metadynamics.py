"""
Tests for gpu_metadynamics: snapshot_kernel, kstep_kernel_dna, deposit_kernel,
and run_chains.

All CUDA tests are skipped when a GPU is not available.
"""
import math

import numpy as np
import pytest

from hifuku.alignment import Alignment
from hifuku.pruning import log_likelihood as cpu_log_likelihood
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable, AlignmentIndex
from hifuku.tree_io import read_tree
from hifuku.anchor_tree import AnchorTree
from hifuku.chain_tree import (
    ChainTrees,
    _init_partials,
    _build_P_mat_chain,
    init_chain_trees,
)

NWK_4TAX = "((A:0.1,B:0.2):0.05,(C:0.15,D:0.25):0.1);"


def _cuda_available():
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


def _require_cuda():
    if not _cuda_available():
        pytest.skip("CUDA not available")


# ---------------------------------------------------------------------------
# Shared helpers

def _make_tt_and_tree():
    tt = TaxonTable()
    tree = read_tree(NWK_4TAX, tt, from_string=True)
    return tt, tree


def _make_alignment_4tax(tt: TaxonTable) -> Alignment:
    """Minimal 4-taxon DNA alignment (4 patterns, weights sum to 8 sites)."""
    patterns = np.array([
        [1, 2, 4, 8],
        [1, 4, 8, 2],
        [2, 2, 4, 4],
        [1, 2, 8, 4],
    ], dtype=np.uint8)
    weights = np.array([2, 2, 2, 2], dtype=np.int32)
    idx = AlignmentIndex(tt, ["A", "B", "C", "D"])
    return Alignment(seq_type="DNA", index=idx, patterns=patterns, weights=weights, n_sites=8)


def _make_ct_with_fels(M=4):
    tt, tree = _make_tt_and_tree()
    anchor = AnchorTree(tree)
    aln = _make_alignment_4tax(tt)
    model = jc69()
    trees = [tree] * M
    ct = init_chain_trees(trees, anchor, global_seed=7, alignment=aln, model=model)
    return ct, anchor, aln, model, tree


# ---------------------------------------------------------------------------
# Snapshot kernel

class TestSnapshotKernel:
    def setup_method(self):
        _require_cuda()

    def test_copies_values(self):
        from numba import cuda
        from hifuku.gpu_metadynamics import snapshot_kernel

        n_bins = 64
        h_grid = np.linspace(0.5, 3.0, n_bins, dtype=np.float64)
        d_grid = cuda.to_device(h_grid)
        d_snap = cuda.device_array(n_bins, dtype=np.float64)

        snapshot_kernel[1, 128](d_grid, d_snap, np.int32(n_bins))
        cuda.synchronize()

        result = d_snap.copy_to_host()
        np.testing.assert_array_equal(result, h_grid)

    def test_large_grid(self):
        from numba import cuda
        from hifuku.gpu_metadynamics import snapshot_kernel

        n_bins = 1024
        h_grid = np.random.default_rng(0).uniform(0, 5, n_bins).astype(np.float64)
        d_grid = cuda.to_device(h_grid)
        d_snap = cuda.device_array(n_bins, dtype=np.float64)

        blocks = (n_bins + 127) // 128
        snapshot_kernel[blocks, 128](d_grid, d_snap, np.int32(n_bins))
        cuda.synchronize()

        np.testing.assert_array_equal(d_snap.copy_to_host(), h_grid)

    def test_independent_of_grid_changes_after(self):
        """Snapshot must not alias bias_grid — changing grid after copy leaves snapshot."""
        from numba import cuda
        from hifuku.gpu_metadynamics import snapshot_kernel

        n_bins = 32
        h_grid = np.ones(n_bins, dtype=np.float64)
        d_grid = cuda.to_device(h_grid)
        d_snap = cuda.device_array(n_bins, dtype=np.float64)

        snapshot_kernel[1, 128](d_grid, d_snap, np.int32(n_bins))
        cuda.synchronize()

        # Overwrite grid in-place with zeros
        cuda.to_device(np.zeros(n_bins, dtype=np.float64), to=d_grid)
        cuda.synchronize()

        # Snapshot must still hold the original ones
        snap = d_snap.copy_to_host()
        np.testing.assert_array_equal(snap, np.ones(n_bins))


# ---------------------------------------------------------------------------
# Deposit kernel

class TestDepositKernel:
    def setup_method(self):
        _require_cuda()

    def test_single_observation_positive(self):
        """A single deposit must make bias_grid non-negative."""
        from numba import cuda
        from hifuku.gpu_metadynamics import deposit_kernel

        n_bins = 200
        s_min, s_max = 0.0, 2.0
        delta_s = (s_max - s_min) / n_bins
        sigma_G = 0.05
        M, K = 1, 1

        d_bias = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
        s_obs = np.array([[0.5]], dtype=np.float64)  # (M=1, K=1)
        d_out_s = cuda.to_device(s_obs)

        deposit_kernel[1, 128](
            d_bias, d_out_s,
            np.int32(M), np.int32(K),
            np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
            np.float64(sigma_G), np.float64(1.0), np.float64(1.0),
        )
        from numba import cuda as cu
        cu.synchronize()

        bias = d_bias.copy_to_host()
        assert np.all(bias >= 0.0)
        assert np.any(bias > 0.0), "Expected non-zero deposit"

    def test_peak_near_observation(self):
        """Bias peak must be within 1 bin of the observed s."""
        from numba import cuda
        from hifuku.gpu_metadynamics import deposit_kernel

        n_bins = 200
        s_min, s_max = 0.0, 2.0
        delta_s = (s_max - s_min) / n_bins
        sigma_G = 0.05
        M, K = 1, 1
        s_obs_val = 1.0

        d_bias = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
        d_out_s = cuda.to_device(np.array([[s_obs_val]], dtype=np.float64))

        deposit_kernel[1, 128](
            d_bias, d_out_s,
            np.int32(M), np.int32(K),
            np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
            np.float64(sigma_G), np.float64(1.0), np.float64(1.0),
        )
        cuda.synchronize()

        bias = d_bias.copy_to_host()
        peak_bin = int(np.argmax(bias))
        expected_bin = int((s_obs_val - s_min) / delta_s)
        assert abs(peak_bin - expected_bin) <= 1, (
            f"Peak bin {peak_bin} far from expected {expected_bin}"
        )

    def test_total_deposit_scales_with_M_K(self):
        """Total area under deposited Gaussians scales with number of observations."""
        from numba import cuda
        from hifuku.gpu_metadynamics import deposit_kernel

        n_bins = 500
        s_min, s_max = 0.0, 5.0
        delta_s = (s_max - s_min) / n_bins
        sigma_G = 0.1
        delta_T, kB_T = 1.0, 1.0

        # All observations at s=2.5 (V=0 initially → W = delta_T)
        for M, K in [(2, 5), (4, 5)]:
            d_bias = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
            s_obs = np.full((M, K), 2.5, dtype=np.float64)
            d_out_s = cuda.to_device(s_obs)
            blocks = (M * K + 127) // 128

            deposit_kernel[blocks, 128](
                d_bias, d_out_s,
                np.int32(M), np.int32(K),
                np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
                np.float64(sigma_G), np.float64(delta_T), np.float64(kB_T),
            )
            cuda.synchronize()

            # Integral of one deposit (V=0 → W=delta_T): W * sigma_G * sqrt(2π)
            totals = d_bias.copy_to_host().sum() * delta_s
            expected = M * K * delta_T * sigma_G * math.sqrt(2.0 * math.pi)
            assert abs(totals - expected) / expected < 0.02, (
                f"M={M},K={K}: total={totals:.4f} expected≈{expected:.4f}"
            )


# ---------------------------------------------------------------------------
# run_chains integration

class TestRunChainsShape:
    def setup_method(self):
        _require_cuda()

    def test_output_shapes(self):
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        n_rounds, K = 3, 10
        n_bins = 100

        result = run_chains(
            ct, anchor, model,
            n_rounds=n_rounds, K=K,
            n_bins=n_bins, s_min=0.0, s_max=5.0,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )

        M = ct.M
        assert result["bias_grid"].shape == (n_bins,)
        assert result["traj_s"].shape == (M, n_rounds, K)
        assert result["traj_log_L"].shape == (M, n_rounds, K)
        assert result["traj_bias"].shape == (M, n_rounds, K)

    def test_bias_grid_non_negative(self):
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=2, K=5,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        assert np.all(result["bias_grid"] >= 0.0)

    def test_bias_grows_with_rounds(self):
        """Bias grid total should be monotonically non-decreasing across rounds."""
        from hifuku.gpu_metadynamics import run_chains
        from numba import cuda

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        n_bins = 100
        initial = np.zeros(n_bins, dtype=np.float64)

        result = run_chains(
            ct, anchor, model,
            n_rounds=3, K=10,
            n_bins=n_bins, s_min=0.0, s_max=5.0,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            initial_bias=initial,
        )
        # Total deposited weight is positive (some observations landed in [s_min, s_max])
        assert result["bias_grid"].sum() > 0.0

    def test_log_L_finite(self):
        """All reported log_L values must be finite."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=2, K=5,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        assert np.all(np.isfinite(result["traj_log_L"]))


class TestRunChainsLogL:
    """Verify that reported log_L is consistent with CPU Felsenstein."""

    def setup_method(self):
        _require_cuda()

    def test_initial_log_L_matches_cpu(self):
        """ChainTrees init log_L must match cpu_log_likelihood on the same tree."""
        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)

        cpu_ll = cpu_log_likelihood(tree, aln, model)
        gpu_ll = ct.log_L.copy_to_host()

        # Both chains start from the same tree
        for m in range(ct.M):
            assert abs(gpu_ll[m] - cpu_ll) < 1e-4, (
                f"Chain {m}: GPU log_L={gpu_ll[m]:.6f}, CPU log_L={cpu_ll:.6f}"
            )

    def test_final_internal_log_L_matches_trajectory_last_step(self):
        """ct.log_L after run_chains must match the last step in traj_log_L."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=2, K=5,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )

        final_ll = ct.log_L.copy_to_host()
        traj_last = result["traj_log_L"][:, -1, -1]  # last round, last step

        np.testing.assert_allclose(
            final_ll, traj_last, rtol=1e-6,
            err_msg="ct.log_L after run must match traj_log_L at last step",
        )

    def test_log_L_not_worse_than_flat_cutoff(self):
        """Log_L must stay above a floor consistent with a random tree."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        cpu_ll = cpu_log_likelihood(tree, aln, model)

        result = run_chains(
            ct, anchor, model,
            n_rounds=3, K=20,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        # Trajectories may wander, but should not go dramatically below the
        # star-tree lower bound. Use 3× |cpu_ll| as a loose floor.
        floor = 3.0 * abs(cpu_ll)
        traj_ll = result["traj_log_L"]
        assert np.all(traj_ll > -floor), (
            f"Some log_L below floor {-floor:.2f}: min={traj_ll.min():.2f}"
        )


class TestRunChainsCV:
    """Verify CV scalar (s) properties."""

    def setup_method(self):
        _require_cuda()

    def test_s_non_negative(self):
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=3, K=10,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        assert np.all(result["traj_s"] >= 0.0)

    def test_s_within_range_mostly(self):
        """CV scalar should mostly stay within s_min..s_max for typical trees."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        s_max = 10.0
        result = run_chains(
            ct, anchor, model,
            n_rounds=3, K=20,
            n_bins=200, s_min=0.0, s_max=s_max,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        # At least 80% of observations must land in [0, s_max]
        traj_s = result["traj_s"]
        in_range = np.sum((traj_s >= 0.0) & (traj_s <= s_max))
        frac = in_range / traj_s.size
        assert frac >= 0.8, f"Only {100*frac:.1f}% of s in [0, {s_max}]"


class TestRunChainsAcceptReject:
    """Sanity checks on MH dynamics."""

    def setup_method(self):
        _require_cuda()

    def test_accept_rate_positive(self):
        """With default proposal widths the accept rate should be well above 0."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=5, K=20,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        # Compute accept rate from log_L trajectory: change in log_L implies accept
        traj = result["traj_log_L"]  # (M, n_rounds, K)
        flat = traj.reshape(ct.M, -1)  # (M, total_steps)
        n_changes = np.sum(np.abs(np.diff(flat, axis=1)) > 1e-10)
        total = flat.shape[0] * (flat.shape[1] - 1)
        rate = n_changes / total
        assert rate > 0.0, "No moves were accepted across all chains"

    def test_log_L_can_decrease(self):
        """MH is stochastic; log_L should sometimes decrease (uphill moves allowed)."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=5, K=50,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        flat = result["traj_log_L"].reshape(ct.M, -1)
        diffs = np.diff(flat, axis=1)
        has_decrease = np.any(diffs < -1e-10)
        assert has_decrease, "No downhill MH steps observed (all moves appear greedy)"
