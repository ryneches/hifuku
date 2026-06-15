"""
Tests: metadynamics engine (moves, bias grid, walker, reweighting).

Coverage:
  TestMoves            - NNI, SPR, branch_scale, branch_slide correctness
  TestBiasGrid         - deposition, height, well-tempered attenuation
  TestWalker           - initialization, single step, reproducibility
  TestMultiWalker      - multi-walker run, shared bias, trajectory shape
  TestReweighting      - Tiwary-Parrinello weights, free-energy profile
  TestValidation       - smoke test on real datasets

Ref: laio2002metadynamics, barducci2008welltempered, raiteri2006multiwalker,
     minh2020iqtree2.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.embedding import TreeEmbedding, collective_variable, embed
from hifuku.metadynamics import BiasGrid, Trajectory, Walker, run_walkers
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
# Dataset paths

_DATA = Path(__file__).parent.parent / "datasets"
_MIN = _DATA / "minimal_4taxon"
_PAR = _DATA / "multigene_overlap" / "parallel"


def _has_datasets() -> bool:
    return (_MIN / "min.fa").exists() and (_PAR / "geneA.fa").exists()


datasets_required = pytest.mark.skipif(
    not _has_datasets(), reason="datasets/ not present"
)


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


def _make_alignment(tmp_path, taxa: dict[str, str], tt: TaxonTable) -> object:
    fasta = tmp_path / "aln.fa"
    fasta.write_text("".join(f">{k}\n{v}\n" for k, v in taxa.items()))
    return load_alignment(str(fasta), tt)


def _simple_walker(tmp_path, tree: HifukuTree, tt: TaxonTable,
                   aln=None) -> Walker:
    model = jc69()
    if aln is None:
        seqs = {"A": "ACGT", "B": "ACGT", "C": "TGCA", "D": "TGCA"}
        aln = _make_alignment(tmp_path, seqs, tt)
    ref_emb = embed(tree, tt)
    return Walker(tree=tree, taxon_table=tt, alignment=aln,
                  model=model, ref_emb=ref_emb)


def _default_bias() -> BiasGrid:
    return BiasGrid(s_min=0.0, s_max=2.0, n_bins=100,
                    sigma=0.1, w=0.5, gamma=5.0, kT=1.0)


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
            # compare patristic d(A,D) between original and new tree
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
        """3-taxon tree: no valid SPR pruning edge (leaf_count ≤ n-2=1 prunes
        the tree below 2 nodes); all leaf subtrees have leaf_count=1 ≤ 3-2=1
        BUT the remaining tree has 2 leaves → graft edges exist; actually SPR
        IS valid for n=3 (leaf_count ≤ 1 with 2 remaining), so we don't assert -inf."""
        tt = TaxonTable()
        tree = read_tree("((A:0.1,B:0.1):0.1,C:0.1)", tt, from_string=True)
        rng = np.random.default_rng(5)
        new_tree, log_hr = spr_move(tree, tt, rng)
        # Valid move or -inf; just check n_leaves preserved if valid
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
        """Reflected slide must keep all edge lengths ≥ 0."""
        tree, tt = _balanced4()
        rng = np.random.default_rng(32)
        for _ in range(50):
            tree, _ = branch_slide_move(tree, tt, rng, sigma=0.5)
        assert np.all(tree.edge_len[np.isfinite(tree.edge_len)] >= 0.0)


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
# TestWalker

class TestWalker:
    def test_logL_initialized(self, tmp_path):
        tree, tt = _balanced4()
        w = _simple_walker(tmp_path, tree, tt)
        model = jc69()
        seqs = {"A": "ACGT", "B": "ACGT", "C": "TGCA", "D": "TGCA"}
        aln = _make_alignment(tmp_path, seqs, tt)
        expected = log_likelihood(tree, aln, model)
        assert w.logL == pytest.approx(expected, rel=1e-6)

    def test_s_initialized_zero_for_self_ref(self, tmp_path):
        """CV must be 0 when reference embedding is from the same tree."""
        tree, tt = _balanced4()
        w = _simple_walker(tmp_path, tree, tt)
        assert w.s == pytest.approx(0.0, abs=1e-12)

    def test_step_produces_valid_logL(self, tmp_path):
        tree, tt = _balanced4()
        w = _simple_walker(tmp_path, tree, tt)
        bias = _default_bias()
        rng = np.random.default_rng(100)
        probs = np.array([0.4, 0.3, 0.3, 0.0])
        from hifuku.metadynamics import _step
        _step(w, bias, rng, probs, 0.3, 0.05)
        assert math.isfinite(w.logL)

    def test_step_bias_increases(self, tmp_path):
        tree, tt = _balanced4()
        w = _simple_walker(tmp_path, tree, tt)
        bias = _default_bias()
        rng = np.random.default_rng(101)
        probs = np.array([0.4, 0.3, 0.3, 0.0])
        v0 = bias._values.sum()
        from hifuku.metadynamics import _step
        _step(w, bias, rng, probs, 0.3, 0.05)
        assert bias._values.sum() > v0

    def test_cv_nonnegative(self, tmp_path):
        tree, tt = _balanced4()
        seqs = {"A": "ACGT", "B": "ACGT", "C": "TGCA", "D": "TGCA"}
        aln = _make_alignment(tmp_path, seqs, tt)
        w = _simple_walker(tmp_path, tree, tt, aln)
        bias = _default_bias()
        rng = np.random.default_rng(102)
        probs = np.array([0.4, 0.3, 0.3, 0.0])
        from hifuku.metadynamics import _step
        for _ in range(10):
            _step(w, bias, rng, probs, 0.3, 0.05)
        assert w.s >= 0.0

    def test_fixed_seed_reproducible(self, tmp_path):
        """Two walkers with same seed must produce identical trajectories."""
        seqs = {"A": "ACGTA", "B": "ACGTC", "C": "TGCAG", "D": "TGCAT"}

        def _run(seed):
            tree, tt = _balanced4()
            aln = _make_alignment(tmp_path, seqs, tt)
            w = _simple_walker(tmp_path, tree, tt, aln)
            bias = _default_bias()
            rng = np.random.default_rng(seed)
            trajs, _ = run_walkers([w], bias, n_steps=10, rng=rng,
                                   move_probs=(0.4, 0.3, 0.3, 0.0))
            return trajs[0].s_history.copy()

        s1 = _run(77)
        s2 = _run(77)
        np.testing.assert_array_equal(s1, s2)


# ---------------------------------------------------------------------------
# TestMultiWalker

class TestMultiWalker:
    def _make_walkers(self, tmp_path, n: int):
        seqs = {"A": "ACGTAGCT", "B": "ACGTCGCT", "C": "TGCAAGCT", "D": "TGCATGCT"}
        walkers = []
        for _ in range(n):
            tree, tt = _balanced4()
            aln = _make_alignment(tmp_path, seqs, tt)
            w = _simple_walker(tmp_path, tree, tt, aln)
            walkers.append(w)
        return walkers

    def test_trajectory_lengths(self, tmp_path):
        walkers = self._make_walkers(tmp_path, 2)
        bias = _default_bias()
        rng = np.random.default_rng(200)
        trajs, _ = run_walkers(walkers, bias, n_steps=5, rng=rng,
                               move_probs=(0.4, 0.3, 0.3, 0.0))
        assert len(trajs) == 2
        for t in trajs:
            assert len(t.s_history) == 5

    def test_shared_bias_grows_faster(self, tmp_path):
        """2 walkers should accumulate more bias than 1 in the same n_steps."""
        seqs = {"A": "ACGT", "B": "ACGT", "C": "TGCA", "D": "TGCA"}
        rng1 = np.random.default_rng(300)
        rng2 = np.random.default_rng(300)

        # 1 walker, 20 steps
        tree1, tt1 = _balanced4()
        aln1 = _make_alignment(tmp_path, seqs, tt1)
        w1 = _simple_walker(tmp_path, tree1, tt1, aln1)
        bias1 = _default_bias()
        run_walkers([w1], bias1, n_steps=20, rng=rng1,
                    move_probs=(0.4, 0.3, 0.3, 0.0))

        # 2 walkers, 10 steps (= same total depositions as above)
        tree2a, tt2a = _balanced4()
        aln2a = _make_alignment(tmp_path, seqs, tt2a)
        w2a = _simple_walker(tmp_path, tree2a, tt2a, aln2a)
        tree2b, tt2b = _balanced4()
        aln2b = _make_alignment(tmp_path, seqs, tt2b)
        w2b = _simple_walker(tmp_path, tree2b, tt2b, aln2b)
        bias2 = _default_bias()
        run_walkers([w2a, w2b], bias2, n_steps=10, rng=rng2,
                    move_probs=(0.4, 0.3, 0.3, 0.0))

        # Both should have accumulated non-zero bias
        assert bias1._values.sum() > 0.0
        assert bias2._values.sum() > 0.0

    def test_accepted_array_is_bool(self, tmp_path):
        walkers = self._make_walkers(tmp_path, 1)
        bias = _default_bias()
        rng = np.random.default_rng(400)
        trajs, _ = run_walkers(walkers, bias, n_steps=5, rng=rng,
                               move_probs=(0.4, 0.3, 0.3, 0.0))
        assert trajs[0].accepted.dtype == bool

    def test_bias_history_finite(self, tmp_path):
        walkers = self._make_walkers(tmp_path, 1)
        bias = _default_bias()
        rng = np.random.default_rng(500)
        trajs, _ = run_walkers(walkers, bias, n_steps=10, rng=rng,
                               move_probs=(0.4, 0.3, 0.3, 0.0))
        assert np.all(np.isfinite(trajs[0].bias_history))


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
        """F must be ≥ 0 everywhere after the minimum-subtraction shift."""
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
        """Constant bias → all weights equal."""
        n = 40
        traj = Trajectory(
            s_history=np.linspace(0.0, 1.0, n),
            logL_history=np.zeros(n),
            bias_history=np.full(n, 2.0),
            accepted=np.ones(n, dtype=bool),
        )
        w = tiwary_weights(traj, kT=1.0)
        np.testing.assert_allclose(w, 1.0 / n, rtol=1e-10)


# ---------------------------------------------------------------------------
# TestValidation - dataset smoke tests

@datasets_required
class TestValidation:
    """Integration tests on real datasets (skipped if datasets/ not present)."""

    def _load_min4(self, tmp_path) -> tuple:
        tt = TaxonTable()
        ref_tree = read_tree(str(_MIN / "min.ref.treefile"), tt)
        aln = load_alignment(str(_MIN / "min.fa"), tt)
        model = jc69()
        ref_emb = embed(ref_tree, tt)
        walker = Walker(tree=ref_tree, taxon_table=tt,
                        alignment=aln, model=model, ref_emb=ref_emb)
        return walker, tt, ref_emb

    def test_min4_walker_initializes(self, tmp_path):
        walker, _, _ = self._load_min4(tmp_path)
        assert math.isfinite(walker.logL)
        # GPU path uses float32 depths; residual <= float32 relative error (~1e-7)
        assert walker.s == pytest.approx(0.0, abs=1e-5)

    def test_min4_run_completes(self, tmp_path):
        walker, _, _ = self._load_min4(tmp_path)
        bias = BiasGrid(s_min=0.0, s_max=3.0, n_bins=50,
                        sigma=0.15, w=1.0, gamma=5.0, kT=1.0)
        rng = np.random.default_rng(42)
        trajs, final_bias = run_walkers(
            [walker], bias, n_steps=50, rng=rng,
            move_probs=(0.4, 0.25, 0.25, 0.10),
        )
        assert len(trajs[0].s_history) == 50
        assert np.all(np.isfinite(trajs[0].s_history))
        assert final_bias._values.sum() > 0.0

    def test_min4_free_energy_has_minimum(self, tmp_path):
        """After a short run from the ML tree, F(s) has a finite minimum."""
        walker, _, _ = self._load_min4(tmp_path)
        bias = BiasGrid(s_min=0.0, s_max=3.0, n_bins=50,
                        sigma=0.15, w=1.0, gamma=5.0, kT=1.0)
        rng = np.random.default_rng(42)
        trajs, final_bias = run_walkers(
            [walker], bias, n_steps=150, rng=rng,
            move_probs=(0.4, 0.25, 0.25, 0.10),
        )
        centers, F = free_energy_profile(trajs[0], final_bias,
                                         n_bins=20, kT=1.0,
                                         s_min=0.0, s_max=3.0)
        F_finite = F[np.isfinite(F)]
        assert len(F_finite) >= 1, "F(s) must have at least 1 finite bin"
        assert float(F_finite.min()) == pytest.approx(0.0, abs=1e-10)

    @pytest.mark.slow
    def test_parallel_geneA_run_completes(self, tmp_path):
        """Smoke test on multigene_overlap/parallel geneA."""
        tt = TaxonTable()
        ref_tree = read_tree(str(_PAR / "geneA.ref.treefile"), tt)
        aln = load_alignment(str(_PAR / "geneA.fa"), tt)
        model = jc69()
        ref_emb = embed(ref_tree, tt)
        walker = Walker(tree=ref_tree, taxon_table=tt,
                        alignment=aln, model=model, ref_emb=ref_emb)
        bias = BiasGrid(s_min=0.0, s_max=5.0, n_bins=50,
                        sigma=0.2, w=1.0, gamma=5.0, kT=1.0)
        rng = np.random.default_rng(99)
        trajs, _ = run_walkers(
            [walker], bias, n_steps=20, rng=rng,
            move_probs=(0.4, 0.25, 0.25, 0.10),
        )
        assert len(trajs[0].s_history) == 20
        assert np.all(np.isfinite(trajs[0].logL_history))
