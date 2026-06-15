"""
Tests: tree embedding and collective variable.

Three correctness criteria encoded as tests:
  1. Restriction-invariance: pruning a taxon leaves shared pair-distances identical.
  2. Label-awareness: swapping two leaf names changes the embedding vector.
  3. Zero-length-edge: an internal zero-length edge (from polytomy binarisation)
     does not corrupt distances.

Additional tests:
  - Patristic distances match hand-computed values on known topologies.
  - Topological distances are integer-valued and correct.
  - masked_distance geometry: symmetry, self-distance = 0, triangle inequality.
  - CV = 0 for reference tree, CV > 0 for different tree.
  - n_pairs and _pair_idx helpers.
  - ValueError on n_global mismatch and no co-observed coordinates.

Ref: billera2001bhv, robinson1981rf.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hifuku.embedding import (
    TreeEmbedding,
    _pair_idx,
    collective_variable,
    embed,
    masked_distance,
    n_pairs,
)
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def _cuda_available() -> bool:
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


cuda_required = pytest.mark.skipif(
    not _cuda_available(), reason="CUDA not available"
)


# ---------------------------------------------------------------------------
# Helpers

def _tt(*names: str) -> TaxonTable:
    """Build a TaxonTable from a list of names (registers them in order)."""
    tt = TaxonTable()
    for name in names:
        tt.require(name)
    return tt


def _tree(newick: str, tt: TaxonTable) -> object:
    return read_tree(newick, tt, from_string=True)


# ---------------------------------------------------------------------------
# Index helper tests

class TestIndexHelpers:
    def test_n_pairs_2(self):
        assert n_pairs(2) == 1

    def test_n_pairs_4(self):
        assert n_pairs(4) == 6

    def test_pair_idx_n4(self):
        n = 4
        assert _pair_idx(0, 1, n) == 0
        assert _pair_idx(0, 2, n) == 1
        assert _pair_idx(0, 3, n) == 2
        assert _pair_idx(1, 2, n) == 3
        assert _pair_idx(1, 3, n) == 4
        assert _pair_idx(2, 3, n) == 5

    def test_pair_idx_matches_triu(self):
        n = 5
        rows, cols = np.triu_indices(n, k=1)
        for k, (i, j) in enumerate(zip(rows, cols)):
            assert _pair_idx(int(i), int(j), n) == k


# ---------------------------------------------------------------------------
# Patristic distances on known topologies

class TestPatristicDistances:
    def test_2taxon_patristic(self):
        """(A:0.3,B:0.5): d(A,B) = 0.3+0.5 = 0.8."""
        tt = _tt("A", "B")
        tree = _tree("(A:0.3,B:0.5)", tt)
        emb = embed(tree, tt)
        # Only one pair: (A=0, B=1)
        assert abs(emb.coords[0] - 0.8) < 1e-12

    def test_2taxon_topo(self):
        """(A:0.3,B:0.5): topological distance = 2 edges (A→root→B)."""
        tt = _tt("A", "B")
        tree = _tree("(A:0.3,B:0.5)", tt)
        emb = embed(tree, tt)
        assert emb.topo[0] == 2.0

    def test_3taxon_patristic(self):
        """((A:0.1,B:0.2):0.3,C:0.4): check all three pairs."""
        tt = _tt("A", "B", "C")
        tree = _tree("((A:0.1,B:0.2):0.3,C:0.4)", tt)
        emb = embed(tree, tt)
        # d(A,B) = 0.1+0.2 = 0.3
        # d(A,C) = 0.1+0.3+0.4 = 0.8
        # d(B,C) = 0.2+0.3+0.4 = 0.9
        assert abs(emb.coords[_pair_idx(0, 1, 3)] - 0.3) < 1e-12  # A,B
        assert abs(emb.coords[_pair_idx(0, 2, 3)] - 0.8) < 1e-12  # A,C
        assert abs(emb.coords[_pair_idx(1, 2, 3)] - 0.9) < 1e-12  # B,C

    def test_3taxon_topo(self):
        """((A:0.1,B:0.2):0.3,C:0.4): topological distances."""
        tt = _tt("A", "B", "C")
        tree = _tree("((A:0.1,B:0.2):0.3,C:0.4)", tt)
        emb = embed(tree, tt)
        # d_topo(A,B) = 2 edges (A→internal→B)
        # d_topo(A,C) = 3 edges (A→internal→root→C)
        # d_topo(B,C) = 3 edges
        assert emb.topo[_pair_idx(0, 1, 3)] == 2.0
        assert emb.topo[_pair_idx(0, 2, 3)] == 3.0
        assert emb.topo[_pair_idx(1, 2, 3)] == 3.0

    def test_4taxon_caterpillar_patristic(self):
        """(((A:0.1,B:0.1):0.1,C:0.1):0.1,D:0.1): all six pairs."""
        tt = _tt("A", "B", "C", "D")
        tree = _tree("(((A:0.1,B:0.1):0.1,C:0.1):0.1,D:0.1)", tt)
        emb = embed(tree, tt)
        # Tree: (((A:0.1,B:0.1):0.1,C:0.1):0.1,D:0.1)
        # depth: A=0.1+0.1+0.1=0.3, B=0.3, C=0.1+0.1=0.2, D=0.1
        # LCAs: LCA(A,B)=AB-internal at depth 0.2; LCA(A,C)=ABC-internal at depth 0.1
        # LCA(A,D)=root at depth 0; LCA(C,D)=root at depth 0
        # d(A,B) = 0.3+0.3-2*0.2 = 0.2
        # d(A,C) = 0.3+0.2-2*0.1 = 0.3
        # d(A,D) = 0.3+0.1-2*0   = 0.4
        # d(B,C) = 0.3+0.2-2*0.1 = 0.3
        # d(B,D) = 0.3+0.1-2*0   = 0.4
        # d(C,D) = 0.2+0.1-2*0   = 0.3
        n = 4
        assert abs(emb.coords[_pair_idx(0, 1, n)] - 0.2) < 1e-12  # A,B
        assert abs(emb.coords[_pair_idx(0, 2, n)] - 0.3) < 1e-12  # A,C
        assert abs(emb.coords[_pair_idx(0, 3, n)] - 0.4) < 1e-12  # A,D
        assert abs(emb.coords[_pair_idx(1, 2, n)] - 0.3) < 1e-12  # B,C
        assert abs(emb.coords[_pair_idx(1, 3, n)] - 0.4) < 1e-12  # B,D
        assert abs(emb.coords[_pair_idx(2, 3, n)] - 0.3) < 1e-12  # C,D

    def test_absent_taxa_are_nan(self):
        """Pairs involving absent taxa are NaN."""
        tt = _tt("A", "B", "C", "D")
        # Tree only has A, B, C (no D)
        tree = _tree("((A:0.1,B:0.1):0.1,C:0.1)", tt)
        emb = embed(tree, tt)
        n = 4
        assert np.isnan(emb.coords[_pair_idx(0, 3, n)])  # A,D
        assert np.isnan(emb.coords[_pair_idx(1, 3, n)])  # B,D
        assert np.isnan(emb.coords[_pair_idx(2, 3, n)])  # C,D
        assert not np.isnan(emb.coords[_pair_idx(0, 1, n)])  # A,B present
        assert not np.isnan(emb.coords[_pair_idx(0, 2, n)])  # A,C present

    def test_n_global_stored(self):
        tt = _tt("A", "B", "C")
        tree = _tree("((A:0.1,B:0.1):0.1,C:0.1)", tt)
        emb = embed(tree, tt)
        assert emb.n_global == 3
        assert len(emb.coords) == n_pairs(3)


# ---------------------------------------------------------------------------
# CRITERION 1: Restriction-invariance

class TestRestrictionInvariance:
    """
    Pruning a taxon must leave shared pair-distances identical.

    Concretely: embed(tree, tt)[i,j] == embed(restrict(tree, subset), tt)[i,j]
    for all pairs (i,j) both in subset.
    """

    def test_4taxon_drop_one(self):
        """Drop D from a 4-taxon tree; A,B,C distances must be unchanged."""
        tt = _tt("A", "B", "C", "D")
        tree4 = _tree("(((A:0.1,B:0.2):0.15,C:0.3):0.05,D:0.4)", tt)

        tree3 = tree4.restrict(["A", "B", "C"])

        emb4 = embed(tree4, tt)
        emb3 = embed(tree3, tt)

        n = 4
        for gi, gj in [(0, 1), (0, 2), (1, 2)]:  # A-B, A-C, B-C
            e4 = emb4.coords[_pair_idx(gi, gj, n)]
            e3 = emb3.coords[_pair_idx(gi, gj, n)]
            assert abs(e4 - e3) < 1e-12, (
                f"Pair ({gi},{gj}): embed4={e4:.8f} embed3={e3:.8f}"
            )

    def test_5taxon_drop_two(self):
        """Drop C,D from a 5-taxon tree; A,B,E distances must be unchanged."""
        tt = _tt("A", "B", "C", "D", "E")
        tree5 = _tree(
            "((A:0.1,B:0.1):0.05,(C:0.2,(D:0.1,E:0.15):0.1):0.05)",
            tt,
        )
        tree_abe = tree5.restrict(["A", "B", "E"])

        emb5 = embed(tree5, tt)
        emb_abe = embed(tree_abe, tt)

        n = 5
        for gi, gj in [(0, 1), (0, 4), (1, 4)]:  # A-B, A-E, B-E
            e5 = emb5.coords[_pair_idx(gi, gj, n)]
            eabe = emb_abe.coords[_pair_idx(gi, gj, n)]
            assert abs(e5 - eabe) < 1e-12, (
                f"Pair ({gi},{gj}): emb5={e5:.8f} emb_abe={eabe:.8f}"
            )

    def test_topo_restriction_invariance(self):
        """Topological distances are also restriction-invariant."""
        tt = _tt("A", "B", "C", "D")
        tree4 = _tree("((A:0.1,B:0.2):0.15,(C:0.3,D:0.1):0.05)", tt)
        tree2 = tree4.restrict(["A", "B"])
        emb4 = embed(tree4, tt)
        emb2 = embed(tree2, tt)
        n = 4
        assert emb4.topo[_pair_idx(0, 1, n)] == emb2.topo[_pair_idx(0, 1, n)]


# ---------------------------------------------------------------------------
# CRITERION 2: Label-awareness

class TestLabelAwareness:
    """
    Swapping two leaf names must change the embedding.

    A tree with A and B at certain positions has a specific embedding;
    swapping A and B (same topology, same branch lengths, different labeling)
    gives a different embedding.
    """

    def test_swap_leaves_changes_embedding(self):
        """Asymmetric tree: swapping A↔B changes the embedding."""
        # A is on the short branch, B on the long branch
        tt = _tt("A", "B", "C")
        tree_orig = _tree("((A:0.1,B:0.5):0.2,C:0.3)", tt)
        tree_swap = _tree("((B:0.1,A:0.5):0.2,C:0.3)", tt)

        emb_orig = embed(tree_orig, tt)
        emb_swap = embed(tree_swap, tt)

        # d(A,C) should differ: 0.1+0.2+0.3=0.6 vs 0.5+0.2+0.3=1.0
        n = 3
        d_ac_orig = emb_orig.coords[_pair_idx(0, 2, n)]
        d_ac_swap = emb_swap.coords[_pair_idx(0, 2, n)]
        assert abs(d_ac_orig - d_ac_swap) > 1e-6, (
            f"Swapping A↔B should change d(A,C): {d_ac_orig} vs {d_ac_swap}"
        )

    def test_symmetric_tree_swap_unchanged(self):
        """Fully symmetric tree: swapping two leaves in a mirror position gives same distances."""
        # Star tree: all leaves equidistant; but in a binary tree we can have
        # a balanced tree where A and B subtree is symmetric.
        tt = _tt("A", "B", "C", "D")
        tree_orig = _tree("((A:0.1,B:0.1):0.2,(C:0.1,D:0.1):0.2)", tt)
        tree_swap = _tree("((B:0.1,A:0.1):0.2,(C:0.1,D:0.1):0.2)", tt)
        emb_orig = embed(tree_orig, tt)
        emb_swap = embed(tree_swap, tt)
        # A and B have symmetric roles: all pair distances are identical after swap
        # d(A,B) is same; d(A,C)=d(B,C), d(A,D)=d(B,D): after relabeling they swap
        # After swap: d(B,C) in swap = d(A,C) in orig, and vice versa
        n = 4
        # In orig: d(A,C) == d(B,C) by symmetry
        assert abs(emb_orig.coords[_pair_idx(0, 2, n)] - emb_swap.coords[_pair_idx(1, 2, n)]) < 1e-12

    def test_relabel_changes_embedding_asymmetric(self):
        """Any asymmetric relabeling that breaks symmetry must change the embedding."""
        tt = _tt("A", "B", "C", "D")
        tree_orig = _tree("(((A:0.1,B:0.2):0.1,C:0.3):0.1,D:0.4)", tt)
        # Swap A and D: very different branch lengths
        tree_ad = _tree("(((D:0.1,B:0.2):0.1,C:0.3):0.1,A:0.4)", tt)
        emb_orig = embed(tree_orig, tt)
        emb_ad = embed(tree_ad, tt)
        # d(A,B) in orig = 0.3; in tree_ad the leaf "A" is now at 0.4 from root
        assert not np.allclose(emb_orig.coords, emb_ad.coords, equal_nan=True)


# ---------------------------------------------------------------------------
# CRITERION 3: Zero-length internal edges (from polytomy binarisation)

class TestZeroLengthEdge:
    """
    Zero-length internal edges (from polytomy binarisation, D-006) must not
    corrupt distances: a zero-length internal edge means two leaves attached to
    it are still separated by the sum of their respective edge lengths.
    """

    def test_zero_length_internal_does_not_affect_patristic(self):
        """
        Tree with explicit 0-length internal edge: the patristic distance
        between the two children equals their branch lengths only.
        """
        tt = _tt("A", "B", "C")
        # Internal edge between root and ABC-subtree has length 0
        tree = _tree("((A:0.2,B:0.3):0.0,C:0.5)", tt)
        emb = embed(tree, tt)
        n = 3
        assert abs(emb.coords[_pair_idx(0, 1, n)] - 0.5) < 1e-12  # d(A,B)=0.2+0.3
        assert abs(emb.coords[_pair_idx(0, 2, n)] - 0.7) < 1e-12  # d(A,C)=0.2+0.0+0.5
        assert abs(emb.coords[_pair_idx(1, 2, n)] - 0.8) < 1e-12  # d(B,C)=0.3+0.0+0.5

    def test_zero_length_topo_is_two_edges(self):
        """A zero-length but real internal edge still counts as an edge hop."""
        tt = _tt("A", "B", "C")
        tree = _tree("((A:0.2,B:0.3):0.0,C:0.5)", tt)
        emb = embed(tree, tt)
        n = 3
        # d_topo(A,C) = A→internal(0-len)→root→C = 3 hops
        assert emb.topo[_pair_idx(0, 2, n)] == 3.0


# ---------------------------------------------------------------------------
# masked_distance tests

class TestMaskedDistance:
    def test_self_distance_zero(self):
        tt = _tt("A", "B", "C")
        tree = _tree("((A:0.1,B:0.2):0.1,C:0.3)", tt)
        emb = embed(tree, tt)
        assert masked_distance(emb, emb) < 1e-12

    def test_symmetry(self):
        tt = _tt("A", "B", "C")
        tree1 = _tree("((A:0.1,B:0.2):0.1,C:0.3)", tt)
        tree2 = _tree("((A:0.2,B:0.1):0.2,C:0.1)", tt)
        emb1 = embed(tree1, tt)
        emb2 = embed(tree2, tt)
        assert abs(masked_distance(emb1, emb2) - masked_distance(emb2, emb1)) < 1e-12

    def test_triangle_inequality(self):
        tt = _tt("A", "B", "C")
        tree1 = _tree("((A:0.1,B:0.2):0.1,C:0.3)", tt)
        tree2 = _tree("((A:0.2,B:0.3):0.2,C:0.1)", tt)
        tree3 = _tree("((A:0.3,B:0.1):0.3,C:0.2)", tt)
        emb1 = embed(tree1, tt)
        emb2 = embed(tree2, tt)
        emb3 = embed(tree3, tt)
        d12 = masked_distance(emb1, emb2)
        d23 = masked_distance(emb2, emb3)
        d13 = masked_distance(emb1, emb3)
        assert d13 <= d12 + d23 + 1e-12

    def test_masked_uses_only_shared_coords(self):
        """Distance computed only over non-NaN pairs in both embeddings."""
        tt = _tt("A", "B", "C", "D")
        # tree1 has A,B,C (no D); tree2 has B,C,D (no A)
        tree1 = _tree("((A:1.0,B:1.0):1.0,C:1.0)", tt)
        tree2 = _tree("((B:2.0,C:2.0):2.0,D:2.0)", tt)
        emb1 = embed(tree1, tt)
        emb2 = embed(tree2, tt)
        # Only B-C pair is co-observed
        # tree1 d(B,C) = 1.0+1.0+1.0 = 3.0  (B→AB-internal→root→C)
        # tree2 d(B,C) = 2.0+2.0     = 4.0  (B→BC-internal→C)
        # masked_distance = |4.0 - 3.0| = 1.0
        d = masked_distance(emb1, emb2)
        assert abs(d - 1.0) < 1e-12

    def test_n_global_mismatch_raises(self):
        tt3 = _tt("A", "B", "C")
        tt4 = _tt("A", "B", "C", "D")
        tree3 = _tree("((A:0.1,B:0.1):0.1,C:0.1)", tt3)
        tree4 = _tree("(((A:0.1,B:0.1):0.1,C:0.1):0.1,D:0.1)", tt4)
        emb3 = embed(tree3, tt3)
        emb4 = embed(tree4, tt4)
        with pytest.raises(ValueError, match="mismatch"):
            masked_distance(emb3, emb4)

    def test_no_shared_coords_raises(self):
        """Two trees with completely disjoint taxa raise ValueError."""
        tt = _tt("A", "B", "C", "D")
        tree_ab = _tree("(A:0.1,B:0.1)", tt)
        # Manually craft an embedding with only C,D non-NaN
        emb_ab = embed(tree_ab, tt)
        tree_cd = _tree("(C:0.1,D:0.1)", tt)
        emb_cd = embed(tree_cd, tt)
        with pytest.raises(ValueError, match="co-observed"):
            masked_distance(emb_ab, emb_cd)


# ---------------------------------------------------------------------------
# Collective variable tests

class TestCollectiveVariable:
    def test_cv_zero_for_reference(self):
        """s(T_ref, T_ref) = 0."""
        tt = _tt("A", "B", "C")
        tree = _tree("((A:0.2,B:0.1):0.15,C:0.3)", tt)
        ref_emb = embed(tree, tt)
        assert collective_variable(tree, ref_emb, tt) < 1e-12

    def test_cv_positive_for_different_tree(self):
        """s(T, T_ref) > 0 when T ≠ T_ref."""
        tt = _tt("A", "B", "C")
        ref_tree = _tree("((A:0.2,B:0.1):0.15,C:0.3)", tt)
        other_tree = _tree("((A:0.5,B:0.4):0.3,C:0.1)", tt)
        ref_emb = embed(ref_tree, tt)
        assert collective_variable(other_tree, ref_emb, tt) > 1e-6

    def test_cv_increases_with_branch_length(self):
        """Longer branches → larger CV from reference."""
        tt = _tt("A", "B", "C")
        ref_tree = _tree("((A:0.1,B:0.1):0.1,C:0.1)", tt)
        ref_emb = embed(ref_tree, tt)
        near_tree = _tree("((A:0.15,B:0.15):0.15,C:0.15)", tt)
        far_tree = _tree("((A:0.5,B:0.5):0.5,C:0.5)", tt)
        cv_near = collective_variable(near_tree, ref_emb, tt)
        cv_far = collective_variable(far_tree, ref_emb, tt)
        assert cv_far > cv_near

    def test_cv_with_subset_tree(self):
        """CV works when tree is a restricted subset of the reference namespace."""
        tt = _tt("A", "B", "C", "D")
        ref_tree = _tree("(((A:0.1,B:0.1):0.1,C:0.1):0.1,D:0.1)", tt)
        ref_emb = embed(ref_tree, tt)
        # Restricted tree: only A, B, C
        tree_abc = ref_tree.restrict(["A", "B", "C"])
        # CV compares only A-B, A-C, B-C pairs (D absent in both on overlap)
        cv = collective_variable(tree_abc, ref_emb, tt)
        assert isinstance(cv, float)
        assert cv >= 0.0


# ---------------------------------------------------------------------------
# GPU embedding tests

@cuda_required
class TestGPUTreeEmbedder:
    """
    GPUTreeEmbedder must agree with the CPU embed()/collective_variable() to
    float32 precision (~1e-5 absolute for typical branch lengths).
    """

    def test_cv_near_zero_for_reference_tree(self):
        """s(T_ref) <= float32 rounding (~1e-5) when evaluated against itself."""
        tt = _tt("A", "B", "C", "D")
        ref_tree = _tree("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1)", tt)
        ref_emb = embed(ref_tree, tt)
        from hifuku.gpu_embedding import GPUTreeEmbedder
        emb = GPUTreeEmbedder(ref_emb, tt, ref_tree)
        assert emb(ref_tree) == pytest.approx(0.0, abs=1e-5)

    def test_cv_agrees_with_cpu(self):
        """GPU CV matches CPU collective_variable to float32 precision."""
        tt = _tt("A", "B", "C", "D")
        ref_tree = _tree("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1)", tt)
        other_tree = _tree("(((A:0.2,B:0.15):0.05,C:0.3):0.1,D:0.05)", tt)
        ref_emb = embed(ref_tree, tt)
        from hifuku.gpu_embedding import GPUTreeEmbedder
        emb = GPUTreeEmbedder(ref_emb, tt, ref_tree)
        gpu_s = emb(other_tree)
        cpu_s = collective_variable(other_tree, ref_emb, tt)
        assert gpu_s == pytest.approx(cpu_s, rel=1e-4)

    def test_cv_positive_for_different_tree(self):
        """GPU CV > 0 for a tree that differs from the reference."""
        tt = _tt("A", "B", "C", "D")
        ref_tree = _tree("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1)", tt)
        other_tree = _tree("(((A:0.5,B:0.4):0.3,C:0.2):0.1,D:0.05)", tt)
        ref_emb = embed(ref_tree, tt)
        from hifuku.gpu_embedding import GPUTreeEmbedder
        emb = GPUTreeEmbedder(ref_emb, tt, ref_tree)
        assert emb(other_tree) > 1e-4

    def test_full_coords_agrees_with_cpu(self):
        """GPU full_coords matches embed().coords to float32 precision."""
        tt = _tt("A", "B", "C", "D")
        ref_tree = _tree("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1)", tt)
        other_tree = _tree("(((A:0.2,B:0.15):0.05,C:0.3):0.1,D:0.05)", tt)
        ref_emb = embed(ref_tree, tt)
        from hifuku.gpu_embedding import GPUTreeEmbedder
        emb = GPUTreeEmbedder(ref_emb, tt, ref_tree)
        gpu_coords = emb.full_coords(other_tree)
        cpu_coords = embed(other_tree, tt).coords
        mask = ~np.isnan(cpu_coords)
        assert np.allclose(gpu_coords[mask], cpu_coords[mask], rtol=1e-4, atol=1e-5)

    def test_full_coords_nan_for_absent_taxa(self):
        """full_coords leaves NaN for global pairs where a taxon is absent."""
        tt = _tt("A", "B", "C", "D")
        # Tree only has A, B, C
        ref_tree = _tree("((A:0.1,B:0.1):0.1,C:0.1)", tt)
        ref_emb = embed(ref_tree, tt)
        from hifuku.gpu_embedding import GPUTreeEmbedder
        emb = GPUTreeEmbedder(ref_emb, tt, ref_tree)
        coords = emb.full_coords(ref_tree)
        n = 4
        assert np.isnan(coords[_pair_idx(0, 3, n)])  # A,D absent
        assert np.isnan(coords[_pair_idx(1, 3, n)])  # B,D absent
        assert np.isnan(coords[_pair_idx(2, 3, n)])  # C,D absent
        assert not np.isnan(coords[_pair_idx(0, 1, n)])  # A,B present

    def test_cv_monotone_with_distance(self):
        """GPU CV increases as the tree moves further from reference."""
        tt = _tt("A", "B", "C")
        ref_tree = _tree("((A:0.1,B:0.1):0.1,C:0.1)", tt)
        near_tree = _tree("((A:0.15,B:0.15):0.15,C:0.15)", tt)
        far_tree = _tree("((A:0.5,B:0.5):0.5,C:0.5)", tt)
        ref_emb = embed(ref_tree, tt)
        from hifuku.gpu_embedding import GPUTreeEmbedder
        emb = GPUTreeEmbedder(ref_emb, tt, ref_tree)
        assert emb(near_tree) < emb(far_tree)
