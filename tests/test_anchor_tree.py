"""
Tests for anchor_tree.AnchorTree.

Verifies:
  - Pairwise reference distances (d_ref_flat) against embedding.py oracle
  - Per-leaf row sums (R_ref)
  - C_ref scalar
  - ref_cross per internal node
  - GPU device arrays match host arrays (requires CUDA)
  - patristic() accessor
"""
import math
import numpy as np
import pytest

from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree, _parse_newick
from hifuku.embedding import embed, _pair_idx as global_pair_idx
from hifuku.anchor_tree import AnchorTree, _pair_idx

# ---------------------------------------------------------------------------
# Shared Newick fixtures

NWK_4TAX = "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)"
NWK_5TAX = "((A:0.1,B:0.2):0.3,(C:0.4,(D:0.5,E:0.6):0.7):0.8)"

# Known hand-computed patristic distances for NWK_4TAX (unrooted):
#   depth_p: A=0.4, B=0.5, C=1.0, D=1.1, root=0
#   LCA(A,B)=left_internal depth=0.3; LCA(A,C)=LCA(A,D)=LCA(B,C)=LCA(B,D)=root depth=0
KNOWN_4TAX = {
    ("A", "B"): 0.3,   # 0.4+0.5-0.6
    ("A", "C"): 1.4,   # 0.4+1.0-0.0
    ("A", "D"): 1.5,   # 0.4+1.1-0.0
    ("B", "C"): 1.5,   # 0.5+1.0-0.0
    ("B", "D"): 1.6,   # 0.5+1.1-0.0
    ("C", "D"): 0.9,   # 1.0+1.1-1.2
}


def _name_to_local(tree) -> dict:
    return {tree.names[k]: k for k in range(tree.n_leaves)}


# ---------------------------------------------------------------------------

class TestPairIdx:
    def test_monotone(self):
        n = 5
        indices = [_pair_idx(i, j, n) for i in range(n) for j in range(i + 1, n)]
        assert indices == list(range(n * (n - 1) // 2))

    def test_matches_embedding(self):
        for n in [4, 6, 10]:
            for i in range(n):
                for j in range(i + 1, n):
                    assert _pair_idx(i, j, n) == global_pair_idx(i, j, n)


class TestAnchorTreeDistances:
    def setup_method(self):
        tt = TaxonTable()
        self.tree = read_tree(NWK_4TAX, tt, from_string=True)
        self.at = AnchorTree(self.tree)
        self.name_to_local = _name_to_local(self.tree)
        self.tt = tt

    def test_n_leaves(self):
        assert self.at.n_leaves == 4

    def test_n_pairs(self):
        assert self.at.n_pairs == 6

    def test_leaf_names_present(self):
        assert set(self.at.leaf_names) == {"A", "B", "C", "D"}

    def test_known_distances(self):
        nl = self.name_to_local
        for (a, b), expected in KNOWN_4TAX.items():
            li, lj = nl[a], nl[b]
            got = self.at.patristic(li, lj)
            assert abs(got - expected) < 1e-4, f"d({a},{b}): expected {expected}, got {got}"

    def test_patristic_symmetric(self):
        for i in range(self.at.n_leaves):
            for j in range(self.at.n_leaves):
                assert abs(self.at.patristic(i, j) - self.at.patristic(j, i)) < 1e-6

    def test_patristic_self_zero(self):
        for i in range(self.at.n_leaves):
            assert self.at.patristic(i, i) == 0.0

    def test_against_embedding_oracle(self):
        """d_ref_flat matches embed() patristic distances by name."""
        ref_emb = embed(self.tree, self.tt)
        n_global = self.tt.n_taxa
        nl = self.name_to_local
        names = self.at.leaf_names
        for i, na in enumerate(names):
            for j, nb in enumerate(names):
                if j <= i:
                    continue
                gi = self.tt.index_of(na)
                gj = self.tt.index_of(nb)
                global_d = float(ref_emb.coords[global_pair_idx(min(gi, gj), max(gi, gj), n_global)])
                local_d = self.at.patristic(i, j)
                assert abs(local_d - global_d) < 1e-4, f"pair ({na},{nb}): local={local_d} global={global_d}"

    def test_five_taxon(self):
        tt = TaxonTable()
        tree5 = read_tree(NWK_5TAX, tt, from_string=True)
        at5 = AnchorTree(tree5)
        ref_emb = embed(tree5, tt)
        n_global = tt.n_taxa
        nl = _name_to_local(tree5)
        names = at5.leaf_names
        for i, na in enumerate(names):
            for j, nb in enumerate(names):
                if j <= i:
                    continue
                gi = tt.index_of(na)
                gj = tt.index_of(nb)
                global_d = float(ref_emb.coords[global_pair_idx(min(gi, gj), max(gi, gj), n_global)])
                local_d = at5.patristic(i, j)
                assert abs(local_d - global_d) < 1e-4, f"pair ({na},{nb})"


class TestAnchorTreeStatistics:
    def setup_method(self):
        tt = TaxonTable()
        self.tree = read_tree(NWK_4TAX, tt, from_string=True)
        self.at = AnchorTree(self.tree)

    def test_R_ref_row_sums(self):
        """R_ref[k] == sum of d_ref_flat entries in row k."""
        n = self.at.n_leaves
        d = self.at.d_ref_flat
        for k in range(n):
            expected = sum(
                float(d[_pair_idx(min(k, j), max(k, j), n)])
                for j in range(n) if j != k
            )
            assert abs(float(self.at.R_ref[k]) - expected) < 1e-4, f"R_ref[{k}]"

    def test_R_ref_known_values(self):
        nl = _name_to_local(self.tree)
        R = self.at.R_ref
        # R[A] = 0.3+1.4+1.5=3.2; R[B]=3.4; R[C]=3.8; R[D]=4.0
        assert abs(R[nl["A"]] - 3.2) < 1e-3
        assert abs(R[nl["B"]] - 3.4) < 1e-3
        assert abs(R[nl["C"]] - 3.8) < 1e-3
        assert abs(R[nl["D"]] - 4.0) < 1e-3

    def test_C_ref(self):
        d = self.at.d_ref_flat.astype(np.float64)
        expected = float(np.dot(d, d))
        assert abs(self.at.C_ref - expected) < 1e-8

    def test_C_ref_known(self):
        # 0.09+1.96+2.25+2.25+2.56+0.81 = 9.92
        assert abs(self.at.C_ref - 9.92) < 1e-3

    def test_ref_cross_leaves_zero(self):
        for k in range(self.at.n_leaves):
            assert self.at.ref_cross[k] == 0.0

    def test_ref_cross_internal_nodes(self):
        tree = self.tree
        d = self.at.d_ref_flat
        n = self.at.n_leaves
        for v in range(tree.n_leaves, tree.n_nodes):
            lc = int(tree.left_child[v])
            rc = int(tree.right_child[v])
            # Compute oracle cross sum directly
            left_leaves = [k for k in range(n) if _in_subtree(tree, k, v, left_side=True)]
            right_leaves = [k for k in range(n) if _in_subtree(tree, k, v, left_side=False)]
            expected = sum(
                float(d[_pair_idx(min(li, ri), max(li, ri), n)])
                for li in left_leaves
                for ri in right_leaves
            )
            got = float(self.at.ref_cross[v])
            assert abs(got - expected) < 1e-4, f"ref_cross[{v}]: expected {expected:.4f} got {got:.4f}"

    def test_ref_cross_root_known(self):
        # root: cross sum over (A,B)×(C,D) = 1.4+1.5+1.5+1.6 = 6.0
        root = self.tree.root
        assert abs(self.at.ref_cross[root] - 6.0) < 1e-3


def _in_subtree(tree, leaf: int, node: int, left_side: bool) -> bool:
    """True if leaf is in the left (or right) subtree of node."""
    child = int(tree.left_child[node]) if left_side else int(tree.right_child[node])
    k = leaf
    while k != -1:
        if k == child:
            return True
        if k == node:
            return False
        k = int(tree.parent[k])
    return False


class TestAnchorTreeDevice:
    """Verify GPU device arrays match host arrays (requires CUDA)."""

    def setup_method(self):
        try:
            from numba import cuda
            if not cuda.is_available():
                pytest.skip("CUDA not available")
        except Exception:
            pytest.skip("CUDA not available")
        tt = TaxonTable()
        self.tree = read_tree(NWK_4TAX, tt, from_string=True)
        self.at = AnchorTree(self.tree)

    def test_d_ref_flat_device(self):
        host = self.at.d_d_ref_flat.copy_to_host()
        np.testing.assert_array_equal(host, self.at.d_ref_flat)

    def test_R_ref_device(self):
        host = self.at.d_R_ref.copy_to_host()
        np.testing.assert_array_equal(host, self.at.R_ref)

    def test_ref_cross_device(self):
        host = self.at.d_ref_cross.copy_to_host()
        np.testing.assert_array_equal(host, self.at.ref_cross)
