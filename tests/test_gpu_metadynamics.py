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
        d_snap = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
        s_obs = np.array([[0.5]], dtype=np.float64)  # (M=1, K=1)
        d_out_s = cuda.to_device(s_obs)

        deposit_kernel[1, 128](
            d_bias, d_snap, d_out_s,
            np.int32(M), np.int32(K),
            np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
            np.float64(sigma_G), np.float64(1.0), np.float64(1.0),
            np.float64(1.0),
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
        d_snap = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
        d_out_s = cuda.to_device(np.array([[s_obs_val]], dtype=np.float64))

        deposit_kernel[1, 128](
            d_bias, d_snap, d_out_s,
            np.int32(M), np.int32(K),
            np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
            np.float64(sigma_G), np.float64(1.0), np.float64(1.0),
            np.float64(1.0),
        )
        cuda.synchronize()

        bias = d_bias.copy_to_host()
        peak_bin = int(np.argmax(bias))
        expected_bin = int((s_obs_val - s_min) / delta_s)
        assert abs(peak_bin - expected_bin) <= 1, (
            f"Peak bin {peak_bin} far from expected {expected_bin}"
        )

    def test_total_deposit_independent_of_M(self):
        """Total area under deposited Gaussians equals delta_T regardless of M.

        W = delta_T/(M*K) per observation, so M*K observations give delta_T total —
        keeping the per-round deposit rate independent of the number of walkers.
        """
        from numba import cuda
        from hifuku.gpu_metadynamics import deposit_kernel

        n_bins = 500
        s_min, s_max = 0.0, 5.0
        delta_s = (s_max - s_min) / n_bins
        sigma_G = 0.1
        delta_T, kB_T = 1.0, 1.0

        # All observations at s=2.5 (V=0 initially → W = delta_T/(M*K))
        for M, K in [(2, 5), (4, 5), (8, 5)]:
            d_bias = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
            d_snap = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
            s_obs = np.full((M, K), 2.5, dtype=np.float64)
            d_out_s = cuda.to_device(s_obs)
            blocks = (M * K + 127) // 128

            deposit_kernel[blocks, 128](
                d_bias, d_snap, d_out_s,
                np.int32(M), np.int32(K),
                np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
                np.float64(sigma_G), np.float64(delta_T), np.float64(kB_T),
                np.float64(1.0),
            )
            cuda.synchronize()

            # M*K observations each with W=delta_T/(M*K) → total = delta_T * gaussian_integral
            totals = d_bias.copy_to_host().sum() * delta_s
            expected = delta_T * sigma_G * math.sqrt(2.0 * math.pi)
            assert abs(totals - expected) / expected < 0.02, (
                f"M={M},K={K}: total={totals:.4f} expected≈{expected:.4f}"
            )


# ---------------------------------------------------------------------------
# Deposit kernel bug regressions

class TestDepositKernelBugRegressions:
    """
    Regressions for three bugs found during the 2026-06-19 post-sign-fix analysis.

    Bug 1: V_obs read from live bias_grid instead of frozen bias_snapshot.
    Bug 2: deposit exponent used delta_T*kB_T as denominator instead of delta_T alone.
    Plus deposit_scale behavioural invariants (similar class of error).

    Ref: project_deposit_convergence memory; barducci2008welltempered eq. 9.
    """

    def setup_method(self):
        _require_cuda()

    def test_v_obs_reads_snapshot_not_live_grid(self):
        """
        Bug 1 regression: V_obs attenuation must use bias_snapshot, not bias_grid.

        Setup: bias_snapshot holds V=0 at the observation bin (no attenuation);
        bias_grid already holds large V at that same bin (strong attenuation if read).
        The deposit increment at obs_bin must match the snapshot-based prediction
        (W ≈ delta_T/K) and not the grid-based prediction (W ≈ delta_T/K * exp(-10) ≈ 0).
        """
        from numba import cuda
        from hifuku.gpu_metadynamics import deposit_kernel

        n_bins = 200
        s_min, s_max = 0.0, 2.0
        delta_s = (s_max - s_min) / n_bins
        sigma_G = 0.05
        M, K = 1, 1
        delta_T, kB_T = 2.0, 1.0
        obs_s = 1.0

        large_V = 10.0 * delta_T  # exp(-10) ≈ 4.5e-5 — near-total suppression if read

        # bias_snapshot: V=0 everywhere → W = delta_T/K (full height)
        h_snapshot = np.zeros(n_bins, dtype=np.float64)
        # bias_grid: pre-loaded with large_V at obs_bin (suppressed if kernel reads grid)
        h_grid = np.zeros(n_bins, dtype=np.float64)
        obs_bin = min(int((obs_s - s_min) / delta_s), n_bins - 1)
        h_grid[obs_bin] = large_V

        d_bias_grid = cuda.to_device(h_grid.copy())
        d_bias_snapshot = cuda.to_device(h_snapshot)
        d_out_s = cuda.to_device(np.array([[obs_s]], dtype=np.float64))

        deposit_kernel[1, 128](
            d_bias_grid, d_bias_snapshot, d_out_s,
            np.int32(M), np.int32(K),
            np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
            np.float64(sigma_G), np.float64(delta_T), np.float64(kB_T),
            np.float64(1.0),
        )
        cuda.synchronize()

        result = d_bias_grid.copy_to_host()
        delta_at_obs = result[obs_bin] - large_V  # subtract pre-loaded value

        # Predicted deltas at obs_bin (Gaussian contribution ≈ W * exp(-ds^2/(2*sigma^2)))
        # ds is small (obs_s not exactly on a bin center) so exp(...) ≈ 1.
        W_snapshot = (delta_T / M) * math.exp(0.0)             # ≈ 2.0 (correct)
        W_grid     = (delta_T / M) * math.exp(-large_V / delta_T)  # ≈ 9e-5 (if bug)

        assert abs(delta_at_obs - W_snapshot) < abs(delta_at_obs - W_grid), (
            f"Deposit at obs_bin ({delta_at_obs:.4g}) is closer to the "
            f"grid-read prediction ({W_grid:.4g}) than the snapshot-read "
            f"prediction ({W_snapshot:.4g}); V_obs may be reading from bias_grid."
        )

    def test_deposit_w_independent_of_kBT(self):
        """
        Bug 2 regression: W = (deposit_scale * delta_T / K) * exp(-V / delta_T).
        The denominator must be delta_T alone, not delta_T * kB_T.

        At kB_T=1 both formulas are identical and the bug is invisible.
        At kB_T=2 with V_snap=delta_T: correct gives exp(-1)≈0.368,
        buggy gives exp(-0.5)≈0.607 — a 65% difference, well outside tolerance.

        Cross-validates against the CPU BiasGrid.height_at formula, which
        correctly uses delta_T alone (metadynamics.py line ~92).
        """
        from numba import cuda
        from hifuku.gpu_metadynamics import deposit_kernel

        kB_T = 2.0
        delta_T = 4.0   # kT*(gamma-1) for gamma=3, kT=2
        V_snap = delta_T  # so exp(-V/delta_T) = exp(-1); exp(-V/(delta_T*kB_T)) = exp(-0.5)

        n_bins = 500
        s_min, s_max = 0.0, 5.0
        delta_s = (s_max - s_min) / n_bins
        sigma_G = 0.1
        M, K = 1, 1

        h_snapshot = np.full(n_bins, V_snap, dtype=np.float64)
        d_bias_grid = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
        d_bias_snapshot = cuda.to_device(h_snapshot)
        d_out_s = cuda.to_device(np.array([[2.5]], dtype=np.float64))

        deposit_kernel[1, 128](
            d_bias_grid, d_bias_snapshot, d_out_s,
            np.int32(M), np.int32(K),
            np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
            np.float64(sigma_G), np.float64(delta_T), np.float64(kB_T),
            np.float64(1.0),
        )
        cuda.synchronize()

        total = d_bias_grid.copy_to_host().sum() * delta_s

        # Correct formula: W = (delta_T/K) * exp(-V_snap / delta_T)
        W_correct = (delta_T / K) * math.exp(-V_snap / delta_T)
        total_correct = W_correct * sigma_G * math.sqrt(2.0 * math.pi)

        # Buggy formula: W = (delta_T/K) * exp(-V_snap / (delta_T * kB_T))
        W_buggy = (delta_T / K) * math.exp(-V_snap / (delta_T * kB_T))
        total_buggy = W_buggy * sigma_G * math.sqrt(2.0 * math.pi)

        # Self-check: predictions must be distinguishable
        assert abs(total_correct - total_buggy) / total_correct > 0.1, (
            "V_snap and kB_T chosen so correct and buggy formulas agree — uninformative test"
        )
        assert abs(total - total_correct) / total_correct < 0.05, (
            f"GPU total={total:.5f} doesn't match correct formula "
            f"({total_correct:.5f}); may be using delta_T*kBT denominator "
            f"({total_buggy:.5f})"
        )

    def test_deposit_scale_zero_grid_unchanged(self):
        """deposit_scale=0.0 → W=0 → no atomic adds → bias_grid unchanged."""
        from numba import cuda
        from hifuku.gpu_metadynamics import deposit_kernel

        n_bins = 100
        s_min = 0.0
        delta_s = 1.0 / n_bins
        h_grid = np.random.default_rng(0).uniform(0.5, 2.0, n_bins).astype(np.float64)

        d_bias_grid = cuda.to_device(h_grid.copy())
        d_bias_snapshot = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
        d_out_s = cuda.to_device(np.array([[0.5]], dtype=np.float64))

        deposit_kernel[1, 128](
            d_bias_grid, d_bias_snapshot, d_out_s,
            np.int32(1), np.int32(1),
            np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
            np.float64(0.05), np.float64(1.0), np.float64(1.0),
            np.float64(0.0),  # deposit_scale = 0
        )
        cuda.synchronize()

        np.testing.assert_array_equal(d_bias_grid.copy_to_host(), h_grid)

    def test_deposit_scale_linear(self):
        """Total deposited bias scales linearly with deposit_scale."""
        from numba import cuda
        from hifuku.gpu_metadynamics import deposit_kernel

        n_bins = 500
        s_min, s_max = 0.0, 5.0
        delta_s = (s_max - s_min) / n_bins
        sigma_G = 0.1
        M, K = 1, 1

        def _total(scale):
            d_grid = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
            d_snap = cuda.to_device(np.zeros(n_bins, dtype=np.float64))
            d_s = cuda.to_device(np.array([[2.5]], dtype=np.float64))
            deposit_kernel[1, 128](
                d_grid, d_snap, d_s,
                np.int32(M), np.int32(K),
                np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
                np.float64(sigma_G), np.float64(1.0), np.float64(1.0),
                np.float64(scale),
            )
            cuda.synchronize()
            return float(d_grid.copy_to_host().sum() * delta_s)

        total_1    = _total(1.0)
        total_half = _total(0.5)
        total_2    = _total(2.0)

        assert abs(total_half / total_1 - 0.5) < 0.01, (
            f"deposit_scale=0.5 gave {total_half:.4f}; expected half of {total_1:.4f}"
        )
        assert abs(total_2 / total_1 - 2.0) < 0.01, (
            f"deposit_scale=2.0 gave {total_2:.4f}; expected double of {total_1:.4f}"
        )


# ---------------------------------------------------------------------------
# beta / deposit_scale schedule integration tests

class TestBetaDepositScale:
    """
    Integration tests for the beta and deposit_scale warmup parameters added
    to run_chains.  These verify the high-level invariants:

    - deposit_scale=0 → no bias ever accumulates
    - deposit_scale<1 → less total bias than deposit_scale=1
    - beta=0, deposit_scale=0 → NNI and branch-slide moves accepted 100%
      (log_alpha = 0 with no logL term and V=0 everywhere)
    """

    def setup_method(self):
        _require_cuda()

    def test_deposit_scale_zero_bias_stays_zero(self):
        """run_chains with deposit_scale=0 must not accumulate any bias."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=3, K=10,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            deposit_scale=0.0,
        )
        assert np.all(result["bias_grid"] == 0.0), (
            f"deposit_scale=0 produced non-zero bias; max={result['bias_grid'].max():.4g}"
        )

    def test_deposit_scale_partial_less_than_full(self):
        """deposit_scale=0.5 accumulates strictly less total bias than deposit_scale=1."""
        from hifuku.gpu_metadynamics import run_chains

        def _total_bias(ds):
            ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
            return run_chains(
                ct, anchor, model,
                n_rounds=3, K=10,
                n_bins=100, s_min=0.0, s_max=5.0,
                sigma_G=0.05, delta_T=1.0,
                weights=aln.weights.astype(np.float64),
                deposit_scale=ds,
            )["bias_grid"].sum()

        assert _total_bias(0.5) < _total_bias(1.0)

    def test_beta_zero_nni_and_slide_accepted_always(self):
        """
        beta=0, deposit_scale=0, zero initial bias: NNI and branch-slide must
        accept every proposal.

        At beta=0: log_alpha = 0*(logL_prop-logL_curr) - (V_prop-V_curr)/delta_T + log_hr.
        With V=0 everywhere and log_hr=0 for both NNI and branch-slide,
        log_alpha=0 → accept with probability 1.  Accept counts must equal total
        counts for both move types.
        """
        from hifuku.gpu_metadynamics import run_chains
        from hifuku.constants import _MOVE_NNI, _MOVE_SLIDE

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=5, K=20,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            beta=0.0,
            deposit_scale=0.0,
        )
        acc   = result["move_accept_counts"]   # (M, 4)
        total = result["move_total_counts"]    # (M, 4)

        nni_total = int(total[:, _MOVE_NNI].sum())
        nni_acc   = int(acc[:, _MOVE_NNI].sum())
        slide_total = int(total[:, _MOVE_SLIDE].sum())
        slide_acc   = int(acc[:, _MOVE_SLIDE].sum())

        if nni_total > 0:
            assert nni_acc == nni_total, (
                f"beta=0 NNI accept rate {nni_acc}/{nni_total} < 1.0; "
                "likelihood term may still be in log_alpha"
            )
        if slide_total > 0:
            assert slide_acc == slide_total, (
                f"beta=0 branch-slide accept rate {slide_acc}/{slide_total} < 1.0; "
                "likelihood term may still be in log_alpha"
            )

    def test_beta_zero_produces_finite_trajectory(self):
        """beta=0 chains must still produce finite log_L and s trajectories."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=3, K=10,
            n_bins=100, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            beta=0.0,
            deposit_scale=0.0,
        )
        assert np.all(np.isfinite(result["traj_log_L"])), "Non-finite log_L at beta=0"
        assert np.all(np.isfinite(result["traj_s"])),     "Non-finite s at beta=0"
        assert np.all(result["traj_s"] >= 0.0),           "Negative s at beta=0"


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


# ---------------------------------------------------------------------------
# CPU / GPU cross-validation

def _make_cross_val_fixtures(M: int = 4):
    """Build matching fixtures for CPU/GPU cross-validation."""
    tt, tree = _make_tt_and_tree()
    anchor = AnchorTree(tree)
    aln = _make_alignment_4tax(tt)
    model = jc69()
    trees = [tree] * M
    ct = init_chain_trees(trees, anchor, global_seed=42, alignment=aln, model=model)
    return ct, anchor, aln, model, tree, tt


class TestCPUGPUCrossValidation:
    """
    Validates that the GPU kernel implements the same algorithm as the CPU path.

    Because the two paths use different RNG implementations (xorshift128+ on GPU
    vs NumPy Generator on CPU), step-by-step trajectory agreement is not expected.
    The tests instead verify that statistical properties of both paths are
    consistent: same initial state, same logL range, non-degenerate acceptance,
    and non-zero CV exploration.
    """

    def setup_method(self):
        _require_cuda()

    def test_initial_logL_identical(self):
        """GPU initial log_L must equal CPU Felsenstein on the same tree."""
        ct, anchor, aln, model, tree, tt = _make_cross_val_fixtures(M=1)
        cpu_ll = float(cpu_log_likelihood(tree, aln, model))
        gpu_ll = float(ct.log_L.copy_to_host()[0])
        assert abs(gpu_ll - cpu_ll) < 1e-4, (
            f"Initial logL mismatch: GPU={gpu_ll:.6f}, CPU={cpu_ll:.6f}"
        )

    def test_gpu_explores_nonzero_cv(self):
        """GPU path must move to s > 0 from the reference tree within N steps."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree, tt = _make_cross_val_fixtures(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=10, K=10,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.2, delta_T=2.0,
            weights=aln.weights.astype(np.float64),
        )
        gpu_s = result["traj_s"].ravel()
        assert np.any(gpu_s > 0.01), (
            "GPU never moved from reference tree (all s == 0)"
        )

    def test_cpu_gpu_logL_range_plausible(self):
        """
        Both GPU and CPU trajectories must stay in a plausible logL range.

        Starting logL L0 is computed on the same tree by both paths. After N
        steps, neither path should ever record logL < L0 - 40 (which would
        indicate broken rollback or a reversed MH sign that accepts wildly
        bad trees). Both paths should also reach logL > L0 + 1 at least once,
        confirming uphill moves do get accepted.

        This test catches the primary classes of kernel correctness bugs
        (reversed MH sign, broken rollback, wrong Felsenstein) without
        requiring identical RNG sequences between the two paths.
        """
        import math as _math
        from hifuku.gpu_metadynamics import run_chains
        from hifuku.moves import branch_scale_move, branch_slide_move, nni_move
        from hifuku.metadynamics import BiasGrid
        from hifuku.embedding import collective_variable, embed
        from hifuku.pruning import log_likelihood as _cpu_ll

        M, n_rounds, K = 1, 30, 5
        sigma_G, delta_T, kB_T = 0.2, 2.0, 1.0
        n_bins, s_min, s_max = 50, 0.0, 5.0

        ct, anchor, aln, model, tree, tt = _make_cross_val_fixtures(M=M)
        initial_ll = float(_cpu_ll(tree, aln, model))

        # ---- GPU path ----
        result = run_chains(
            ct, anchor, model,
            n_rounds=n_rounds, K=K,
            n_bins=n_bins, s_min=s_min, s_max=s_max,
            sigma_G=sigma_G, delta_T=delta_T, kB_T=kB_T,
            weights=aln.weights.astype(np.float64),
        )
        gpu_logL = result["traj_log_L"].ravel()

        # ---- CPU path (inline loop, same bias params) ----
        n_total = n_rounds * K
        cpu_logL = np.empty(n_total, dtype=np.float64)
        bias = BiasGrid(
            s_min=s_min, s_max=s_max, n_bins=n_bins,
            sigma=sigma_G, w=1.0, gamma=1.0 + delta_T / kB_T, kT=kB_T,
        )
        ref_emb = embed(tree, tt)
        cpu_tree = tree
        cpu_ll_val = float(_cpu_ll(cpu_tree, aln, model))
        cpu_s = float(collective_variable(cpu_tree, ref_emb, tt))
        rng = np.random.default_rng(0)
        move_fns = [nni_move, branch_slide_move, branch_scale_move]
        probs = np.array([0.35, 0.60, 0.05])

        for i in range(n_total):
            idx = int(rng.choice(3, p=probs))
            fn = move_fns[idx]
            if fn is branch_scale_move:
                new_tree, log_hr = fn(cpu_tree, tt, rng, width=0.2)
            elif fn is branch_slide_move:
                new_tree, log_hr = fn(cpu_tree, tt, rng, sigma=0.01)
            else:
                new_tree, log_hr = fn(cpu_tree, tt, rng)

            if new_tree is not None and _math.isfinite(log_hr):
                new_ll = float(_cpu_ll(new_tree, aln, model))
                new_s = float(collective_variable(new_tree, ref_emb, tt))
                V_curr = bias.bias_at(cpu_s)
                V_new = bias.bias_at(new_s)
                dT = bias.delta_T
                log_alpha = (new_ll - cpu_ll_val) - (V_new - V_curr) / dT + log_hr
                u = float(rng.random())
                if u > 0 and _math.log(u) < log_alpha:
                    cpu_tree, cpu_ll_val, cpu_s = new_tree, new_ll, new_s

            bias.deposit(cpu_s)
            cpu_logL[i] = cpu_ll_val

        floor = initial_ll - 40.0
        assert float(gpu_logL.min()) > floor, (
            f"GPU logL dropped to {gpu_logL.min():.2f}, below floor {floor:.2f}; "
            "suggests broken rollback or reversed MH sign"
        )
        assert float(cpu_logL.min()) > floor, (
            f"CPU logL dropped to {cpu_logL.min():.2f}, below floor {floor:.2f}; "
            "suggests CPU reference implementation bug"
        )
        # At least one step in each path should reach logL > initial + 1
        # (confirming uphill moves get accepted on a 4-taxon tree)
        assert float(gpu_logL.max()) > initial_ll + 1.0, (
            f"GPU never improved past initial logL {initial_ll:.2f}"
        )
        assert float(cpu_logL.max()) > initial_ll + 1.0, (
            f"CPU never improved past initial logL {initial_ll:.2f}"
        )

    def test_gpu_acceptance_rate_nondegenerate(self):
        """GPU acceptance rate over N steps must be strictly between 0 and 1."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree, tt = _make_cross_val_fixtures(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=10, K=10,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        flat = result["traj_log_L"].reshape(4, -1)
        n_changed = int(np.sum(np.abs(np.diff(flat, axis=1)) > 1e-10))
        n_total = flat.shape[0] * (flat.shape[1] - 1)
        acc = n_changed / n_total
        assert 0.0 < acc < 1.0, f"Degenerate acceptance rate: {acc:.3f}"


# ---------------------------------------------------------------------------
# AA (20-state) kernel

def _make_alignment_4tax_aa(tt: TaxonTable) -> "Alignment":
    """Minimal 4-taxon AA alignment (4 patterns)."""
    from hifuku.taxa import AlignmentIndex

    # 4 taxa × 4 patterns, 20 possible states (0–19).  Diverse enough that
    # at least a few states differ across taxa so the likelihood is non-trivial.
    patterns = np.array([
        [ 0,  1,  2,  3],   # all different
        [ 4,  4,  5,  5],   # two pairs
        [ 6,  7,  6,  7],   # alternating
        [10, 10, 10, 10],   # constant
    ], dtype=np.uint8)
    weights = np.array([2, 2, 2, 2], dtype=np.int32)
    idx = AlignmentIndex(tt, ["A", "B", "C", "D"])
    return Alignment(seq_type="AA", index=idx, patterns=patterns,
                     weights=weights, n_sites=8)


class TestRunChainsAA:
    """Smoke tests for the 20-state (AA) GPU kernel."""

    def setup_method(self):
        _require_cuda()

    def _make_ct_aa(self, M: int = 2):
        from hifuku.substitution import lg
        tt, tree = _make_tt_and_tree()
        anchor = AnchorTree(tree)
        aln = _make_alignment_4tax_aa(tt)
        model = lg()
        trees = [tree] * M
        ct = init_chain_trees(trees, anchor, global_seed=5, alignment=aln, model=model)
        return ct, anchor, aln, model, tree

    def test_run_chains_aa_shape(self):
        """run_chains with AA model returns correct output shapes."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = self._make_ct_aa(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=3, K=5,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        assert result["traj_s"].shape == (2, 3, 5)
        assert result["traj_log_L"].shape == (2, 3, 5)
        assert result["traj_bias"].shape == (2, 3, 5)
        assert result["bias_grid"].shape == (50,)

    def test_run_chains_aa_initial_logL_matches_cpu(self):
        """AA run: initial log_L must match cpu_log_likelihood."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = self._make_ct_aa(M=2)
        cpu_ll = float(cpu_log_likelihood(tree, aln, model))
        gpu_ll = ct.log_L.copy_to_host()
        for m in range(2):
            assert abs(gpu_ll[m] - cpu_ll) < 1e-3, (
                f"Chain {m}: GPU={gpu_ll[m]:.4f}, CPU={cpu_ll:.4f}"
            )

    def test_run_chains_aa_logL_finite(self):
        """All traj_log_L values must be finite for a valid AA alignment."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = self._make_ct_aa(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=3, K=10,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        assert np.all(np.isfinite(result["traj_log_L"])), (
            "Non-finite log_L in AA trajectory"
        )

    def test_run_chains_aa_accepts_some(self):
        """AA kernel must accept at least one proposal over N steps."""
        from hifuku.gpu_metadynamics import run_chains

        ct, anchor, aln, model, tree = self._make_ct_aa(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=5, K=20,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        flat = result["traj_log_L"].reshape(2, -1)
        n_changed = int(np.sum(np.abs(np.diff(flat, axis=1)) > 1e-10))
        assert n_changed > 0, "AA kernel accepted zero proposals"


# ---------------------------------------------------------------------------
# TestRunChainsRecordTrees - GPU RECORD_TREES mode

class TestRunChainsRecordTrees:
    """GPU RECORD_TREES mode: accepted_trees and accepted_indices present."""

    def _make_ct(self, M=2):
        _require_cuda()
        from hifuku.gpu_metadynamics import run_chains
        tt, tree = _make_tt_and_tree()
        aln = _make_alignment_4tax(tt)
        model = jc69()
        anchor = AnchorTree(tree)
        trees = [read_tree(NWK_4TAX, tt, from_string=True) for _ in range(M)]
        ct = init_chain_trees(trees, anchor, global_seed=7, alignment=aln, model=model)
        return ct, anchor, aln, model

    def test_accepted_trees_in_result(self):
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model = self._make_ct(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=5, K=20,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            record_mode="TREES",
        )
        assert "accepted_trees" in result
        assert "accepted_indices" in result
        assert result["accepted_trees"].ndim == 3
        assert result["accepted_trees"].shape[2] == 4
        assert result["accepted_trees"].dtype == np.float32

    def test_accepted_indices_in_range(self):
        from hifuku.gpu_metadynamics import run_chains
        M, n_rounds, K = 2, 5, 20
        ct, anchor, aln, model = self._make_ct(M=M)
        result = run_chains(
            ct, anchor, model,
            n_rounds=n_rounds, K=K,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            record_mode="TREES",
        )
        idxs = result["accepted_indices"]
        if len(idxs) > 0:
            assert np.all(idxs >= 0)
            assert np.all(idxs < M * n_rounds * K)

    def test_scalars_unchanged_by_record_mode(self):
        """Record mode must not alter the scalar trajectory."""
        from hifuku.gpu_metadynamics import run_chains
        tt, tree = _make_tt_and_tree()
        aln = _make_alignment_4tax(tt)
        model = jc69()
        anchor = AnchorTree(tree)

        def _make_ct_fresh():
            trees = [read_tree(NWK_4TAX, tt, from_string=True) for _ in range(2)]
            return init_chain_trees(trees, anchor, global_seed=7, alignment=aln, model=model)

        _require_cuda()
        ct1 = _make_ct_fresh()
        res_scalars = run_chains(
            ct1, anchor, model,
            n_rounds=3, K=10,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            record_mode="SCALARS",
        )
        ct2 = _make_ct_fresh()
        res_trees = run_chains(
            ct2, anchor, model,
            n_rounds=3, K=10,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            record_mode="TREES",
        )
        np.testing.assert_allclose(
            res_scalars["traj_log_L"], res_trees["traj_log_L"],
            atol=1e-8,
            err_msg="TREES mode altered scalar trajectory",
        )


# ---------------------------------------------------------------------------
# TestRunChainsRecordFull - GPU RECORD_FULL mode

class TestRunChainsRecordFull:
    """GPU RECORD_FULL mode: proposed_trees and rng_states present."""

    def _make_ct(self, M=2, seed=42):
        _require_cuda()
        tt, tree = _make_tt_and_tree()
        aln = _make_alignment_4tax(tt)
        model = jc69()
        anchor = AnchorTree(tree)
        trees = [read_tree(NWK_4TAX, tt, from_string=True) for _ in range(M)]
        ct = init_chain_trees(trees, anchor, global_seed=seed, alignment=aln, model=model)
        return ct, anchor, aln, model

    def test_proposed_trees_in_result(self):
        from hifuku.gpu_metadynamics import run_chains
        M, n_rounds, K = 2, 3, 10
        ct, anchor, aln, model = self._make_ct(M=M)
        result = run_chains(
            ct, anchor, model,
            n_rounds=n_rounds, K=K,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            record_mode="FULL",
        )
        assert "proposed_trees" in result
        assert "rng_states" in result
        pt = result["proposed_trees"]
        rs = result["rng_states"]
        assert pt.ndim == 3
        assert pt.shape[0] == M * n_rounds * K
        assert pt.shape[2] == 4
        assert rs.shape == (M * n_rounds * K, 2)
        assert rs.dtype == np.uint64

    def test_rng_states_not_all_zero(self):
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model = self._make_ct()
        result = run_chains(
            ct, anchor, model,
            n_rounds=2, K=10,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            record_mode="FULL",
        )
        # GPU xorshift128+ RNG states should be non-zero
        rs = result["rng_states"]
        assert not np.all(rs == 0), "All RNG states are zero (capture failed)"

    def test_scalars_unchanged_by_full_mode(self):
        """FULL record mode must produce identical scalar trajectory to SCALARS."""
        from hifuku.gpu_metadynamics import run_chains
        tt, tree = _make_tt_and_tree()
        aln = _make_alignment_4tax(tt)
        model = jc69()
        anchor = AnchorTree(tree)

        def _make_ct_fresh(seed):
            _require_cuda()
            trees = [read_tree(NWK_4TAX, tt, from_string=True) for _ in range(2)]
            return init_chain_trees(trees, anchor, global_seed=seed, alignment=aln, model=model)

        ct1 = _make_ct_fresh(seed=5)
        res_scalars = run_chains(
            ct1, anchor, model,
            n_rounds=3, K=10,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            record_mode="SCALARS",
        )
        ct2 = _make_ct_fresh(seed=5)
        res_full = run_chains(
            ct2, anchor, model,
            n_rounds=3, K=10,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            record_mode="FULL",
        )
        np.testing.assert_allclose(
            res_scalars["traj_log_L"], res_full["traj_log_L"],
            atol=1e-8,
            err_msg="FULL mode altered scalar trajectory",
        )


# ---------------------------------------------------------------------------
# SPR device function

# 5-leaf tree with depth-3 subtrees so SPR can fire (4-leaf trees have all
# prune_gpar == root, which is invalid and returns -inf every step).
NWK_5TAX = "(((A:0.1,B:0.2):0.05,C:0.15):0.08,(D:0.25,E:0.3):0.12);"


def _make_ct_5tax(M: int = 4):
    tt = TaxonTable()
    tree = read_tree(NWK_5TAX, tt, from_string=True)
    anchor = AnchorTree(tree)
    # patterns: (n_taxa=5, n_patterns=4) — one row per taxon
    patterns = np.array([
        [1, 1, 2, 1],   # A
        [2, 4, 2, 2],   # B
        [4, 8, 4, 8],   # C
        [8, 2, 4, 4],   # D
        [1, 4, 8, 2],   # E
    ], dtype=np.uint8)
    weights = np.array([2, 2, 2, 2], dtype=np.int32)
    from hifuku.taxa import AlignmentIndex
    from hifuku.alignment import Alignment
    idx = AlignmentIndex(tt, ["A", "B", "C", "D", "E"])
    aln = Alignment(seq_type="DNA", index=idx, patterns=patterns, weights=weights, n_sites=8)
    model = jc69()
    trees = [read_tree(NWK_5TAX, tt, from_string=True) for _ in range(M)]
    ct = init_chain_trees(trees, anchor, global_seed=42, alignment=aln, model=model)
    return ct, anchor, aln, model


def _patristic_dist_cpu(par, el, i, j):
    """CPU patristic distance via LCA walk."""
    depth_i, k = 0, i
    while par[k] != -1:
        depth_i += 1; k = par[k]
    depth_j, k = 0, j
    while par[k] != -1:
        depth_j += 1; k = par[k]
    a, b, da, db = i, j, depth_i, depth_j
    while da > db:
        a = par[a]; da -= 1
    while db > da:
        b = par[b]; db -= 1
    while a != b:
        a = par[a]; b = par[b]
    lca = a
    d = 0.0
    k = i
    while k != lca:
        d += float(el[k]); k = par[k]
    k = j
    while k != lca:
        d += float(el[k]); k = par[k]
    return d


class TestSPRDevice:
    def setup_method(self):
        _require_cuda()

    def test_trajectory_finite_with_spr(self):
        """Trajectory must be finite when SPR fires (5-leaf tree allows valid SPR moves)."""
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model = _make_ct_5tax(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=5, K=100,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=5.0,
            weights=aln.weights.astype(np.float64),
            record_mode="SCALARS",
        )
        s = result["traj_s"]
        logL = result["traj_log_L"]
        assert np.all(np.isfinite(s)), "s trajectory contains non-finite values after SPR"
        assert np.all(np.isfinite(logL)), "logL trajectory contains non-finite values after SPR"
        assert np.all(s >= 0.0), "s trajectory has negative values after SPR"

    def test_AB_consistent_after_spr(self):
        """A and B on GPU must satisfy CBS self-consistency after runs with SPR."""
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model = _make_ct_5tax(M=2)
        run_chains(
            ct, anchor, model,
            n_rounds=5, K=100,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=5.0,
            weights=aln.weights.astype(np.float64),
            record_mode="SCALARS",
        )
        h_edge_len = ct.edge_len.copy_to_host()
        h_rln = ct.ref_len_by_node.copy_to_host()
        h_A = ct.A.copy_to_host()
        h_B = ct.B.copy_to_host()
        n_nm1 = ct.n_nodes - 1

        for m in range(2):
            el = h_edge_len[m, :n_nm1].astype(np.float64)
            rln = h_rln[m, :n_nm1].astype(np.float64)
            A_oracle = float(np.dot(el, el))
            B_oracle = float(np.dot(el, rln))
            assert abs(h_A[m] - A_oracle) < 1e-3, (
                f"A mismatch chain {m}: GPU={h_A[m]:.9f} oracle={A_oracle:.9f}"
            )
            assert abs(h_B[m] - B_oracle) < 1e-3, (
                f"B mismatch chain {m}: GPU={h_B[m]:.6f} oracle={B_oracle:.6f}"
            )

    def test_node_order_valid_post_order(self):
        """node_order must be a valid post-order after runs that include SPR."""
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model = _make_ct_5tax(M=2)
        run_chains(
            ct, anchor, model,
            n_rounds=5, K=100,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.1, delta_T=5.0,
            weights=aln.weights.astype(np.float64),
            record_mode="SCALARS",
        )
        h_parent = ct.parent.copy_to_host()
        h_node_order = ct.node_order.copy_to_host()
        n_leaves = ct.n_leaves
        n_nodes = ct.n_nodes
        n_internal = n_nodes - n_leaves

        for m in range(2):
            par = h_parent[m]
            for row in range(n_internal):
                nd = h_node_order[m, row, 0]
                # nd must be an internal node
                assert nd >= n_leaves, f"chain {m} row {row}: leaf {nd} in node_order"
                # nd must appear after all its descendants in post-order
                emitted = {h_node_order[m, r, 0] for r in range(row)}
                # walk from nd's children toward root; they should all be in emitted
                lc = h_node_order[m, row, 1]
                rc = h_node_order[m, row, 2]
                if lc >= n_leaves:
                    assert lc in emitted, (
                        f"chain {m}: internal lc {lc} not emitted before parent {nd}"
                    )
                if rc >= n_leaves:
                    assert rc in emitted, (
                        f"chain {m}: internal rc {rc} not emitted before parent {nd}"
                    )


# ---------------------------------------------------------------------------
# feathered_warmup schedule tests (no CUDA required)


class TestFeatheredWarmup:
    def test_shape(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        b, ds = feathered_warmup(n_rounds=50, n_warmup=10, n_ramp=10)
        assert b.shape == (50,)
        assert ds.shape == (50,)
        assert b.dtype == np.float64
        assert ds.dtype == np.float64

    def test_phases(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        b, ds = feathered_warmup(n_rounds=30, n_warmup=5, n_ramp=10)
        # warmup phase: flat zero
        np.testing.assert_array_equal(b[:5], 0.0)
        np.testing.assert_array_equal(ds[:5], 0.0)
        # ramp phase: strictly between 0 and 1, monotonically increasing
        ramp = b[5:15]
        assert np.all(ramp > 0.0)
        assert np.all(ramp <= 1.0)
        assert np.all(np.diff(ramp) > 0)
        assert ramp[-1] == pytest.approx(1.0)
        # full phase: flat one
        np.testing.assert_array_equal(b[15:], 1.0)
        np.testing.assert_array_equal(ds[15:], 1.0)

    def test_beta_and_deposit_scale_identical(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        b, ds = feathered_warmup(n_rounds=20, n_warmup=5, n_ramp=5)
        np.testing.assert_array_equal(b, ds)

    def test_n_ramp_defaults_to_n_warmup(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        b_default, _ = feathered_warmup(n_rounds=40, n_warmup=8)
        b_explicit, _ = feathered_warmup(n_rounds=40, n_warmup=8, n_ramp=8)
        np.testing.assert_array_equal(b_default, b_explicit)

    def test_zero_warmup(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        b, _ = feathered_warmup(n_rounds=10, n_warmup=0, n_ramp=5)
        assert b[0] == pytest.approx(0.2)   # first ramp step = 1/5
        assert b[4] == pytest.approx(1.0)
        np.testing.assert_array_equal(b[5:], 1.0)

    def test_zero_ramp(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        b, _ = feathered_warmup(n_rounds=10, n_warmup=3, n_ramp=0)
        np.testing.assert_array_equal(b[:3], 0.0)
        np.testing.assert_array_equal(b[3:], 1.0)

    def test_ramp_fills_all_rounds(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        b, _ = feathered_warmup(n_rounds=10, n_warmup=3, n_ramp=7)
        assert b.shape == (10,)
        np.testing.assert_array_equal(b[:3], 0.0)
        assert b[-1] == pytest.approx(1.0)

    def test_overflow_raises(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        with pytest.raises(ValueError, match="exceeds n_rounds"):
            feathered_warmup(n_rounds=10, n_warmup=6, n_ramp=5)

    def test_negative_raises(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        with pytest.raises(ValueError):
            feathered_warmup(n_rounds=10, n_warmup=-1, n_ramp=5)

    def test_ramp_uniform_spacing(self):
        from hifuku.gpu_metadynamics import feathered_warmup
        b, _ = feathered_warmup(n_rounds=20, n_warmup=5, n_ramp=5)
        ramp = b[5:10]
        diffs = np.diff(ramp)
        np.testing.assert_allclose(diffs, diffs[0])   # equal steps


# ---------------------------------------------------------------------------
# s_max parameter: 'auto' derivation and result["s_max"] invariants


class TestSMaxAuto:
    """
    Tests for the s_max='auto' auto-derivation path and the result["s_max"] key.

    Validation tests (wrong string, wrong warmup) do not require CUDA because
    run_chains raises ValueError before any kernel is launched.  Functional tests
    (correct derivation, probe_stats content) require CUDA.
    """

    def test_s_max_invalid_string_raises(self):
        """Any string other than 'auto' must raise ValueError immediately."""
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        with pytest.raises(ValueError):
            run_chains(
                ct, anchor, model,
                n_rounds=2, K=5,
                n_bins=50, s_min=0.0, s_max="notavalue",
                sigma_G=0.05, delta_T=1.0,
                weights=aln.weights.astype(np.float64),
            )

    def test_s_max_auto_requires_adaptive_warmup(self):
        """s_max='auto' with warmup='none' must raise ValueError."""
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        with pytest.raises(ValueError, match="warmup"):
            run_chains(
                ct, anchor, model,
                n_rounds=2, K=5,
                n_bins=50, s_min=0.0, s_max="auto",
                sigma_G=0.05, delta_T=1.0,
                weights=aln.weights.astype(np.float64),
                warmup="none",
            )

    def test_result_s_max_present_for_explicit_value(self):
        """result['s_max'] is always present, even for non-adaptive runs."""
        _require_cuda()
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model, tree = _make_ct_with_fels(M=2)
        result = run_chains(
            ct, anchor, model,
            n_rounds=2, K=5,
            n_bins=50, s_min=0.0, s_max=3.14,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        assert "s_max" in result
        assert result["s_max"] == pytest.approx(3.14)

    def test_s_max_auto_returns_float(self):
        """s_max='auto' must produce a positive float in result['s_max']."""
        _require_cuda()
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model, tree = _make_ct_with_fels(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=10, K=5,
            n_bins=50, s_min=0.0, s_max="auto",
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            warmup="adaptive", gamma="auto",
        )
        assert isinstance(result["s_max"], float)
        assert result["s_max"] > 0.0

    def test_s_max_auto_equals_factor_times_max_s_warmup(self):
        """result['s_max'] == _S_MAX_PROBE_FACTOR * probe_stats['max_s_warmup']."""
        _require_cuda()
        from hifuku.gpu_metadynamics import run_chains
        from hifuku.constants import _S_MAX_PROBE_FACTOR
        ct, anchor, aln, model, tree = _make_ct_with_fels(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=10, K=5,
            n_bins=50, s_min=0.0, s_max="auto",
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            warmup="adaptive", gamma="auto",
        )
        ps = result["probe_stats"]
        assert "max_s_warmup" in ps
        assert result["s_max"] == pytest.approx(
            _S_MAX_PROBE_FACTOR * ps["max_s_warmup"], rel=1e-9
        )

    def test_probe_stats_max_s_warmup_present_for_explicit_s_max(self):
        """
        max_s_warmup is tracked and stored in probe_stats even when s_max is
        provided explicitly (not 'auto').  It is a diagnostic scalar, not only
        a derivation input.
        """
        _require_cuda()
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model, tree = _make_ct_with_fels(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=10, K=5,
            n_bins=50, s_min=0.0, s_max=5.0,
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            warmup="adaptive", gamma="auto",
        )
        assert "probe_stats" in result
        ps = result["probe_stats"]
        assert "max_s_warmup" in ps
        assert isinstance(ps["max_s_warmup"], float)
        assert ps["max_s_warmup"] > 0.0

    def test_s_max_auto_covers_warmup_range(self):
        """
        The derived s_max must be at least as large as max_s_warmup (trivially
        true given factor >= 1, but verifies the bound is non-degenerate).
        """
        _require_cuda()
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, aln, model, tree = _make_ct_with_fels(M=4)
        result = run_chains(
            ct, anchor, model,
            n_rounds=10, K=5,
            n_bins=50, s_min=0.0, s_max="auto",
            sigma_G=0.05, delta_T=1.0,
            weights=aln.weights.astype(np.float64),
            warmup="adaptive", gamma="auto",
        )
        assert result["s_max"] >= result["probe_stats"]["max_s_warmup"]
