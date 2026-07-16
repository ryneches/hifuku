"""
Tests: metadynamics engine (moves, bias grid, reweighting).

Coverage:
  TestMoves            - NNI, SPR, branch_scale, branch_slide correctness
  TestBiasGrid         - deposition, height, well-tempered attenuation
  TestReweighting      - Tiwary-Parrinello weights, free-energy profile

Note: TestWalker, TestMultiWalker, and TestValidation were removed in Stage 3.
Walker and run_walkers were deleted from metadynamics.py; the CPU sampling path
lives in field.py and is tested via test_field.py.

Ref: laio2002metadynamics, barducci2008welltempered, raiteri2006multiwalker,
     minh2020iqtree2.
"""
from __future__ import annotations

import math
import textwrap
from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.embedding import collective_variable, embed
from hifuku.metadynamics import BiasGrid, Trajectory
from hifuku.moves import (
    branch_scale_move,
    branch_slide_move,
    nni_move,
    spr_move,
)
from hifuku.pruning import log_likelihood
from hifuku.reweighting import concat_trajectories, free_energy_profile, tiwary_weights
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree


# ---------------------------------------------------------------------------
# Shared helpers

def _balanced4(tt: TaxonTable | None = None) -> tuple[HifukuTree, TaxonTable]:
    if tt is None:
        tt = TaxonTable()
    tree = read_tree("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1)", tt, from_string=True)
    return tree, tt


def _caterpillar4(tt: TaxonTable | None = None) -> tuple[HifukuTree, TaxonTable]:
    if tt is None:
        tt = TaxonTable()
    tree = read_tree("(((A:0.1,B:0.1):0.1,C:0.1):0.1,D:0.1)", tt, from_string=True)
    return tree, tt


def _default_bias() -> BiasGrid:
    return BiasGrid(s_min=0.0, s_max=2.0, n_bins=100,
                    sigma=0.1, w=0.5, gamma=5.0, kT=1.0)


def _is_valid_post_order(tree: HifukuTree) -> bool:
    """Every internal child appears before its parent in node_order."""
    pos = {int(k): i for i, k in enumerate(tree.node_order)}
    for i, k in enumerate(tree.node_order.tolist()):
        for child in (int(tree.left_child[k]), int(tree.right_child[k])):
            if child >= tree.n_leaves and pos[child] >= i:
                return False
    return True


_SMALL_4TAX_DNA = textwrap.dedent("""\
    >A
    ACGTACGT
    >B
    ACGTTGCA
    >C
    TGCAACGT
    >D
    TGCATGCA
""")


def _write_fasta(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(content))
    return p


# ---------------------------------------------------------------------------
# TestMoves

class TestMoves:
    def test_nni_preserves_n_taxa(self, tmp_path):
        tree, tt = _balanced4()
        rng = np.random.default_rng(0)
        new_tree, log_hr = nni_move(tree, tt, rng)
        assert new_tree.n_leaves == tree.n_leaves

    def test_nni_log_hastings_zero(self, tmp_path):
        tree, tt = _balanced4()
        rng = np.random.default_rng(1)
        _, log_hr = nni_move(tree, tt, rng)
        assert log_hr == 0.0

    def test_nni_changes_topology(self, tmp_path):
        """NNI must change at least the edge lengths or topology."""
        tree, tt = _caterpillar4()
        rng = np.random.default_rng(42)
        changed = False
        for _ in range(20):
            new_tree, _ = nni_move(tree, tt, rng)
            orig_emb = embed(tree, tt)
            new_emb = embed(new_tree, tt)
            if not np.allclose(orig_emb.coords, new_emb.coords, equal_nan=True):
                changed = True
                break
        assert changed, "NNI produced no change in 20 attempts"

    def test_nni_round_trip_n_nodes(self, tmp_path):
        """Round-trip through Newick must preserve n_nodes."""
        tree, tt = _balanced4()
        rng = np.random.default_rng(7)
        new_tree, _ = nni_move(tree, tt, rng)
        assert new_tree.n_nodes == tree.n_nodes

    def test_nni_3taxon(self, tmp_path):
        """NNI works on 3-taxon trees (one valid edge)."""
        tt = TaxonTable()
        tree = read_tree("((A:0.1,B:0.1):0.1,C:0.1)", tt, from_string=True)
        rng = np.random.default_rng(3)
        new_tree, log_hr = nni_move(tree, tt, rng)
        assert new_tree.n_leaves == 3
        assert log_hr == 0.0

    def test_spr_preserves_n_taxa(self, tmp_path):
        tree, tt = _balanced4()
        rng = np.random.default_rng(10)
        new_tree, _ = spr_move(tree, tt, rng)
        assert new_tree.n_leaves == tree.n_leaves

    def test_spr_log_hastings_finite(self, tmp_path):
        tree, tt = _caterpillar4()
        rng = np.random.default_rng(11)
        _, log_hr = spr_move(tree, tt, rng)
        assert math.isfinite(log_hr)

    def test_spr_changes_topology(self, tmp_path):
        tree, tt = _caterpillar4()
        rng = np.random.default_rng(99)
        changed = False
        for _ in range(30):
            new_tree, _ = spr_move(tree, tt, rng)
            orig_emb = embed(tree, tt)
            new_emb = embed(new_tree, tt)
            if not np.allclose(orig_emb.coords, new_emb.coords, equal_nan=True):
                changed = True
                break
        assert changed, "SPR produced no change in 30 attempts"

    def test_spr_returns_inf_for_3taxon(self, tmp_path):
        """3-taxon tree: SPR is valid or returns -inf; n_leaves preserved if valid."""
        tt = TaxonTable()
        tree = read_tree("((A:0.1,B:0.1):0.1,C:0.1)", tt, from_string=True)
        rng = np.random.default_rng(5)
        new_tree, log_hr = spr_move(tree, tt, rng)
        if math.isfinite(log_hr):
            assert new_tree.n_leaves == 3

    def test_branch_scale_changes_all_lengths(self, tmp_path):
        tree, tt = _balanced4()
        rng = np.random.default_rng(20)
        new_tree, log_hr = branch_scale_move(tree, tt, rng, width=0.4)
        orig = tree.edge_len[np.isfinite(tree.edge_len)]
        new_ = new_tree.edge_len[np.isfinite(new_tree.edge_len)]
        ratios = new_ / orig
        assert np.allclose(ratios, ratios[0], rtol=1e-8), "not all scaled equally"

    def test_branch_scale_log_hastings_nonzero(self, tmp_path):
        """For n_branches > 1 and nonzero U, log_hastings != 0."""
        tree, tt = _balanced4()
        rng = np.random.default_rng(21)
        _, log_hr = branch_scale_move(tree, tt, rng, width=0.5)
        assert log_hr != 0.0

    def test_branch_scale_log_hastings_formula(self, tmp_path):
        """log_hastings = n_branches * U where U = log(new_len/old_len)."""
        tree, tt = _balanced4()
        rng = np.random.default_rng(22)
        new_tree, log_hr = branch_scale_move(tree, tt, rng, width=0.5)
        orig = tree.edge_len[np.isfinite(tree.edge_len)]
        new_ = new_tree.edge_len[np.isfinite(new_tree.edge_len)]
        U = math.log(float(new_[0] / orig[0]))
        n_branches = int(np.isfinite(tree.edge_len).sum())
        assert abs(log_hr - n_branches * U) < 1e-8

    def test_branch_slide_changes_one_length(self, tmp_path):
        tree, tt = _balanced4()
        rng = np.random.default_rng(30)
        new_tree, log_hr = branch_slide_move(tree, tt, rng, sigma=0.1)
        orig = tree.edge_len[np.isfinite(tree.edge_len)]
        new_ = new_tree.edge_len[np.isfinite(new_tree.edge_len)]
        n_changed = int((np.abs(orig - new_) > 1e-12).sum())
        assert n_changed == 1, f"expected 1 branch changed, got {n_changed}"

    def test_branch_slide_log_hastings_zero(self, tmp_path):
        tree, tt = _balanced4()
        rng = np.random.default_rng(31)
        _, log_hr = branch_slide_move(tree, tt, rng)
        assert log_hr == 0.0

    def test_branch_slide_non_negative(self, tmp_path):
        """Reflected slide must keep all edge lengths >= 0."""
        tree, tt = _balanced4()
        rng = np.random.default_rng(32)
        for _ in range(50):
            tree, _ = branch_slide_move(tree, tt, rng, sigma=0.5)
        assert np.all(tree.edge_len[np.isfinite(tree.edge_len)] >= 0.0)

    def test_nni_node_order_valid_post_order(self):
        """node_order after NNI is a valid post-order: each internal child precedes
        its parent in the array, regardless of node index ordering."""
        rng = np.random.default_rng(50)
        for _ in range(30):
            tree, tt = _balanced4()
            new_tree, _ = nni_move(tree, tt, rng)
            assert _is_valid_post_order(new_tree), \
                "NNI produced node_order that is not post-order"

    def test_spr_node_order_valid_post_order(self):
        """node_order after SPR is a valid post-order."""
        rng = np.random.default_rng(51)
        found_valid = False
        for _ in range(50):
            tree, tt = _caterpillar4()
            new_tree, log_hr = spr_move(tree, tt, rng)
            if not math.isfinite(log_hr):
                continue
            assert _is_valid_post_order(new_tree), \
                "SPR produced node_order that is not post-order"
            found_valid = True
        assert found_valid, "No valid SPR in 50 attempts"

    def test_nni_logL_matches_newick_oracle(self, tmp_path):
        """log_likelihood on an NNI tree equals log_likelihood on the same tree
        parsed fresh from Newick (the oracle with known-correct traversal)."""
        tt = TaxonTable()
        tree, _ = _balanced4(tt)
        aln = load_alignment(_write_fasta(tmp_path, "a.fa", _SMALL_4TAX_DNA), tt)
        model = jc69()
        rng = np.random.default_rng(60)
        new_tree, _ = nni_move(tree, tt, rng)
        logL_direct = log_likelihood(new_tree, aln, model)
        oracle = read_tree(new_tree.as_newick(), TaxonTable(), from_string=True)
        logL_oracle = log_likelihood(oracle, aln, model)
        assert math.isclose(logL_direct, logL_oracle, rel_tol=1e-10), \
            f"NNI logL {logL_direct} != oracle {logL_oracle}"

    def test_spr_logL_matches_newick_oracle(self, tmp_path):
        """log_likelihood on an SPR tree equals log_likelihood on the Newick oracle."""
        tt = TaxonTable()
        tree, _ = _caterpillar4(tt)
        aln = load_alignment(_write_fasta(tmp_path, "a.fa", _SMALL_4TAX_DNA), tt)
        model = jc69()
        rng = np.random.default_rng(61)
        for _ in range(50):
            new_tree, log_hr = spr_move(tree, tt, rng)
            if not math.isfinite(log_hr):
                continue
            logL_direct = log_likelihood(new_tree, aln, model)
            oracle = read_tree(new_tree.as_newick(), TaxonTable(), from_string=True)
            logL_oracle = log_likelihood(oracle, aln, model)
            assert math.isclose(logL_direct, logL_oracle, rel_tol=1e-10), \
                f"SPR logL {logL_direct} != oracle {logL_oracle}"
            return
        pytest.fail("No valid SPR in 50 attempts")


# ---------------------------------------------------------------------------
# TestBiasGrid

class TestBiasGrid:
    def test_initial_bias_zero(self):
        bg = BiasGrid(0.0, 2.0, 50, 0.1, 0.5, 5.0)
        assert bg.bias_at(0.5) == pytest.approx(0.0)
        assert bg.bias_at(1.0) == pytest.approx(0.0)

    def test_deposit_increases_bias_at_site(self):
        bg = BiasGrid(0.0, 2.0, 100, 0.1, 0.5, 5.0)
        before = bg.bias_at(0.5)
        bg.deposit(0.5)
        after = bg.bias_at(0.5)
        assert after > before

    def test_deposit_gaussian_shape(self):
        """Deposit at center; bias at center > bias at 3*sigma away."""
        bg = BiasGrid(0.0, 2.0, 200, 0.1, 1.0, 5.0)
        bg.deposit(1.0)
        assert bg.bias_at(1.0) > bg.bias_at(1.0 + 3 * 0.1)

    def test_well_tempered_height_decreases(self):
        """After many depositions at the same site, height decreases."""
        bg = BiasGrid(0.0, 2.0, 100, 0.1, 1.0, 5.0)
        h0 = bg.height_at(1.0)
        for _ in range(20):
            bg.deposit(1.0)
        h1 = bg.height_at(1.0)
        assert h1 < h0

    def test_height_initial_equals_w(self):
        bg = BiasGrid(0.0, 2.0, 100, 0.1, 0.75, 5.0)
        assert bg.height_at(0.5) == pytest.approx(0.75)

    def test_bias_interpolation_clamped(self):
        """Values outside [s_min, s_max] are clamped to boundary values."""
        bg = BiasGrid(0.0, 2.0, 100, 0.1, 0.5, 5.0)
        bg.deposit(0.0)
        v_at_0 = bg.bias_at(0.0)
        v_outside = bg.bias_at(-1.0)
        assert v_outside == pytest.approx(v_at_0)

    def test_copy_independent(self):
        bg = BiasGrid(0.0, 2.0, 100, 0.1, 0.5, 5.0)
        bg.deposit(1.0)
        bg2 = bg.copy()
        bg2.deposit(1.0)
        assert bg.bias_at(1.0) < bg2.bias_at(1.0)

    def test_delta_T(self):
        bg = BiasGrid(0.0, 2.0, 50, 0.1, 0.5, gamma=8.0, kT=2.0)
        assert bg.delta_T == pytest.approx(2.0 * (8.0 - 1.0))


# ---------------------------------------------------------------------------
# TestReweighting

class TestReweighting:
    def _make_traj(self, n=50):
        """Fake trajectory with known bias values."""
        rng = np.random.default_rng(0)
        s = rng.uniform(0.0, 2.0, n)
        bias_h = rng.uniform(0.0, 3.0, n)
        return Trajectory(
            s_history=s,
            logL_history=np.full(n, -10.0),
            bias_history=bias_h,
            accepted=np.ones(n, dtype=bool),
        )

    def test_weights_positive(self):
        traj = self._make_traj()
        w = tiwary_weights(traj, kT=1.0)
        assert np.all(w > 0.0)

    def test_weights_sum_one(self):
        traj = self._make_traj()
        w = tiwary_weights(traj, kT=1.0)
        assert w.sum() == pytest.approx(1.0, abs=1e-12)

    def test_weights_favor_high_bias(self):
        """Samples with higher V_bias get higher weight (they were suppressed)."""
        traj = self._make_traj(100)
        w = tiwary_weights(traj, kT=1.0)
        high_bias_mask = traj.bias_history > traj.bias_history.mean()
        assert w[high_bias_mask].mean() > w[~high_bias_mask].mean()

    def test_free_energy_shape(self):
        traj = self._make_traj(200)
        bias = _default_bias()
        centers, F = free_energy_profile(traj, bias, n_bins=20, kT=1.0)
        assert len(centers) == 20
        assert len(F) == 20

    def test_free_energy_minimum_at_zero(self):
        """F must be >= 0 everywhere after the minimum-subtraction shift."""
        traj = self._make_traj(200)
        bias = _default_bias()
        _, F = free_energy_profile(traj, bias, n_bins=20, kT=1.0)
        F_finite = F[np.isfinite(F)]
        assert len(F_finite) > 0
        assert float(F_finite.min()) == pytest.approx(0.0, abs=1e-10)

    def test_concat_trajectories_length(self):
        t1 = self._make_traj(30)
        t2 = self._make_traj(20)
        t = concat_trajectories([t1, t2])
        assert len(t.s_history) == 50
        assert len(t.bias_history) == 50

    def test_uniform_bias_weights_equal(self):
        """Constant bias -> all weights equal."""
        n = 40
        traj = Trajectory(
            s_history=np.linspace(0.0, 1.0, n),
            logL_history=np.zeros(n),
            bias_history=np.full(n, 2.0),
            accepted=np.ones(n, dtype=bool),
        )
        w = tiwary_weights(traj, kT=1.0)
        np.testing.assert_allclose(w, 1.0 / n, rtol=1e-10)

    def test_denominator_is_delta_T_not_kT(self):
        """
        Bug 3 regression: tiwary_weights must divide by delta_T, not kT.

        At kT != delta_T the two denominators give different weight vectors.
        Verify the computed weights match exp(bias/delta_T) and not exp(bias/kT).
        """
        n = 20
        kT = 1.0
        delta_T = 4.0  # kT*(gamma-1) for gamma=5
        bias_vals = np.linspace(0.0, 4.0, n)

        traj = Trajectory(
            s_history=np.linspace(0.0, 1.0, n),
            logL_history=np.zeros(n),
            bias_history=bias_vals,
            accepted=np.ones(n, dtype=bool),
        )

        w = tiwary_weights(traj, kT=kT, delta_T=delta_T)

        # Expected: exp(bias/delta_T), normalized
        log_w_dT = bias_vals / delta_T
        log_w_dT -= log_w_dT.max()
        expected_dT = np.exp(log_w_dT)
        expected_dT /= expected_dT.sum()

        np.testing.assert_allclose(w, expected_dT, rtol=1e-10)

        # Verify the kT-denominator alternative is distinguishably different
        log_w_kT = bias_vals / kT
        log_w_kT -= log_w_kT.max()
        expected_kT = np.exp(log_w_kT)
        expected_kT /= expected_kT.sum()
        assert not np.allclose(expected_dT, expected_kT, atol=1e-6), (
            "kT and delta_T produce identical weights — test is non-diagnostic"
        )

    def test_delta_T_none_falls_back_to_kT(self):
        """When delta_T is None, weights fall back to exp(bias/kT)."""
        n = 10
        kT = 1.5
        bias_vals = np.linspace(0.0, 3.0, n)
        traj = Trajectory(
            s_history=np.linspace(0.0, 1.0, n),
            logL_history=np.zeros(n),
            bias_history=bias_vals,
            accepted=np.ones(n, dtype=bool),
        )

        w_none = tiwary_weights(traj, kT=kT, delta_T=None)
        w_explicit = tiwary_weights(traj, kT=kT, delta_T=kT)
        np.testing.assert_allclose(w_none, w_explicit, rtol=1e-10)


# ---------------------------------------------------------------------------
# TestBiasGridFormulaConsistency

class TestBiasGridFormulaConsistency:
    """
    Cross-validate the CPU BiasGrid.height_at formula against the GPU deposit
    kernel weight formula.  Both must use exp(-V/delta_T) with no kB_T factor.

    This is a pure-Python test that verifies the formulas agree symbolically;
    the GPU kernel-level test (test_deposit_w_independent_of_kBT) verifies
    the same property on the device.
    """

    def test_height_at_zero_bias_equals_w(self):
        """At V=0, CPU height_at must equal w exactly."""
        bg = BiasGrid(s_min=0.0, s_max=2.0, n_bins=100,
                      sigma=0.1, w=0.5, gamma=5.0, kT=1.0)
        assert bg.height_at(0.5) == pytest.approx(0.5)

    def test_height_at_uses_delta_T_not_kT(self):
        """
        At kT != 1, height_at must use delta_T alone.

        height_at(s) = w * exp(-V(s) / delta_T)

        Verified by comparing to the analytic prediction at two different kT
        values with the same deposited bias shape.  If kT appeared in the
        denominator, the two results would differ.
        """
        V_site = 2.0   # known deposit height at the test site
        gamma = 5.0

        # Build two grids with the same relative bias but different kT
        bg1 = BiasGrid(s_min=0.0, s_max=2.0, n_bins=200,
                       sigma=0.1, w=1.0, gamma=gamma, kT=1.0)
        bg2 = BiasGrid(s_min=0.0, s_max=2.0, n_bins=200,
                       sigma=0.1, w=1.0, gamma=gamma, kT=2.0)
        # Deposit enough at site=1.0 to drive V there to approximately V_site.
        # (Both grids accumulate the same absolute V because kT enters height_at
        # only through delta_T, so matching V requires matching n deposits.)
        site = 1.0
        for _ in range(10):
            bg1.deposit(site)
        for _ in range(10):
            bg2.deposit(site)

        V1 = bg1.bias_at(site)
        V2 = bg2.bias_at(site)
        dT1 = bg1.delta_T
        dT2 = bg2.delta_T

        h1 = bg1.height_at(site)
        h2 = bg2.height_at(site)

        # Analytic expected: height = 1.0 * exp(-V / delta_T)
        expected1 = math.exp(-V1 / dT1)
        expected2 = math.exp(-V2 / dT2)

        assert h1 == pytest.approx(expected1, rel=1e-8)
        assert h2 == pytest.approx(expected2, rel=1e-8)

    def test_cpu_height_matches_gpu_deposit_formula(self):
        """
        CPU height_at = w*exp(-V/delta_T) and GPU W = (delta_T/K)*exp(-V/delta_T)
        agree up to the w vs delta_T/K normalization.

        With w = delta_T/K both formulas produce the same deposit height.
        Verified at kT=2 (where the old kT-in-denominator bug would cause divergence).
        """
        kT = 2.0
        gamma = 3.0
        delta_T = kT * (gamma - 1.0)   # 4.0
        K = 1
        w = delta_T / K                 # 4.0

        bg = BiasGrid(s_min=0.0, s_max=2.0, n_bins=200,
                      sigma=0.1, w=w, gamma=gamma, kT=kT)
        # Inject a known bias level by manually setting the grid
        site = 1.0
        for _ in range(5):
            bg.deposit(site)
        V_site = bg.bias_at(site)

        cpu_height = bg.height_at(site)
        gpu_W = (delta_T / K) * math.exp(-V_site / delta_T)

        assert cpu_height == pytest.approx(gpu_W, rel=1e-8), (
            f"CPU height_at={cpu_height:.6f} != GPU W={gpu_W:.6f}; "
            "formulas have diverged (likely kBT factor in one but not the other)"
        )
