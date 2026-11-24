"""
Tests for split_embedding: clade hash, SplitRef construction, and branch-score scalars.

Invariants verified:
  - clade_hash is unique per node for binary trees with distinct leaf sets
  - clade_hash raises ValueError when global_leaf_indices is None
  - clade_hash is invariant to DFS/Newick ordering when a shared TaxonTable is used
  - build_split_ref produces a sorted, collision-free table
  - init_ref_len_by_node + branch score = 0 when query and ref share
    topology/lengths, even when they come from different DFS orderings
    (cross-gene correctness)
  - the branch score is restriction-invariant across genes: a query from gene B
    restricted to shared taxa gives the same branch score as a gene-A query with
    equal topology on those taxa
  - compute_A / compute_B / init_ref_len_by_node are consistent with
    cv_from_scalars giving 0 when T == T_ref
  - After a simulated branch_slide: A, B match recomputed values
  - After a simulated branch_scale: A, B match recomputed values
  - FNV-64 hash lookup (host _host_lookup) agrees with table contents
"""
import math

import numpy as np
import pytest

from hifuku.tree_io import _parse_newick, read_tree
from hifuku.taxa import TaxonTable
from hifuku.metric.splits import (
    SplitRef,
    _collect_subtree_leaves,
    _fnv64,
    clade_hash,
    build_split_ref,
    init_ref_len_by_node,
    _host_lookup,
)
from hifuku.metric.branch_score import (
    compute_A,
    compute_B,
    cv_from_scalars,
)

# ---------------------------------------------------------------------------
# Small reference trees

NWK_4  = "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)"
NWK_5  = "((A:0.1,B:0.2):0.3,(C:0.4,(D:0.5,E:0.6):0.7):0.8)"
NWK_6  = "((A:0.1,B:0.2):0.15,((C:0.3,D:0.4):0.25,(E:0.5,F:0.6):0.35):0.05)"


def _make_tree(nwk: str):
    """Parse a Newick string and populate global_leaf_indices via a fresh TaxonTable."""
    return read_tree(nwk, TaxonTable(), from_string=True)


# ---------------------------------------------------------------------------

class TestCollectSubtreeLeaves:
    def test_leaf_returns_self(self):
        tree = _parse_newick(NWK_4)
        for v in range(tree.n_leaves):
            assert _collect_subtree_leaves(v, tree.left_child, tree.right_child, tree.n_leaves) == [v]

    def test_root_returns_all(self):
        tree = _parse_newick(NWK_4)
        leaves = _collect_subtree_leaves(
            tree.root, tree.left_child, tree.right_child, tree.n_leaves
        )
        assert leaves == list(range(tree.n_leaves))

    def test_internal_node_5tax(self):
        tree = _parse_newick(NWK_5)
        # Find the internal node whose subtree is {D, E} (DFS left-first leaf order)
        found = False
        for v in range(tree.n_leaves, tree.n_nodes - 1):
            ls = _collect_subtree_leaves(v, tree.left_child, tree.right_child, tree.n_leaves)
            if len(ls) == 2:
                # The pair D-E in leaf-index order; we just check a 2-leaf internal exists
                found = True
                break
        assert found


class TestCladeHash:
    def test_leaf_hash_unique(self):
        tree = _make_tree(NWK_4)
        hashes = [clade_hash(tree, v) for v in range(tree.n_leaves)]
        assert len(set(hashes)) == tree.n_leaves

    def test_all_nodes_unique(self):
        for nwk in [NWK_4, NWK_5, NWK_6]:
            tree = _make_tree(nwk)
            hashes = [clade_hash(tree, v) for v in range(tree.n_nodes - 1)]
            assert len(set(hashes)) == tree.n_nodes - 1, (
                f"hash collision in {nwk}"
            )

    def test_leaf_hash_consistent_with_fnv64(self):
        # With a fresh TaxonTable, global_leaf_indices[v] == v (leaves registered
        # in DFS order), so clade_hash(tree, v) == _fnv64([v]) still holds.
        tree = _make_tree(NWK_4)
        for v in range(tree.n_leaves):
            assert clade_hash(tree, v) == _fnv64([v])


class TestBuildSplitRef:
    def setup_method(self):
        self.tree4 = _make_tree(NWK_4)
        self.ref4  = build_split_ref(self.tree4)

    def test_table_length(self):
        # One entry per unrooted split: the two root-child edges share a key.
        assert len(self.ref4.ref_hashes) == self.tree4.n_nodes - 2

    def test_sorted(self):
        h = self.ref4.ref_hashes
        assert np.all(h[:-1] <= h[1:]), "ref_hashes must be sorted"

    def test_no_hash_collisions(self):
        h = self.ref4.ref_hashes
        assert len(np.unique(h)) == len(h)

    def test_C_matches_sum_of_squares(self):
        ref = self.ref4
        expected = float(np.dot(
            ref.ref_lengths.astype(np.float64),
            ref.ref_lengths.astype(np.float64),
        ))
        assert abs(ref.C - expected) < 1e-10

    def test_lengths_match_split_lens(self):
        tree = self.tree4
        ref = self.ref4
        h2l = {int(ref.ref_hashes[i]): float(ref.ref_lengths[i]) for i in range(len(ref.ref_hashes))}
        merged = tree.split_lengths()
        full = tree.full_value()
        for v in range(tree.n_nodes - 1):
            k = tree.split_key(v, full)
            assert k in h2l
            assert abs(h2l[k] - merged[k]) < 1e-6


class TestHostLookup:
    def test_finds_all_entries(self):
        tree = _make_tree(NWK_5)
        ref  = build_split_ref(tree)
        for i, h in enumerate(ref.ref_hashes):
            idx = _host_lookup(h, ref.ref_hashes)
            assert idx == i

    def test_missing_returns_minus_one(self):
        tree = _make_tree(NWK_4)
        ref  = build_split_ref(tree)
        assert _host_lookup(np.uint64(0xDEADBEEFCAFEBABE), ref.ref_hashes) == -1


class TestInitRefLenByNode:
    def test_self_roundtrip(self):
        """init_ref_len_by_node against itself: each entry is the split's total
        length (the two root-child edges share their merged total)."""
        tree = _make_tree(NWK_5)
        ref = build_split_ref(tree)
        rln = init_ref_len_by_node(tree, ref)
        merged = tree.split_lengths()
        full = tree.full_value()
        for v in range(tree.n_nodes - 1):
            k = tree.split_key(v, full)
            assert abs(float(rln[v]) - merged[k]) < 1e-5

    def test_root_is_zero(self):
        tree = _make_tree(NWK_4)
        ref  = build_split_ref(tree)
        rln  = init_ref_len_by_node(tree, ref)
        assert rln[tree.root] == 0.0


class TestCVScalars:
    def test_cv_zero_for_identical_trees(self):
        """A - 2B + C = 0 when T and T_ref have the same topology and lengths."""
        tree = _make_tree(NWK_6)
        ref  = build_split_ref(tree)
        rln  = init_ref_len_by_node(tree, ref)
        A = compute_A(tree)
        B = compute_B(tree, rln)
        cv = cv_from_scalars(A, B, ref.C)
        assert cv < 1e-6, f"CV should be 0 for identical trees, got {cv}"

    def test_cv_positive_after_branch_perturb(self):
        """Perturbing one branch length from the reference gives CV > 0."""
        tree = _make_tree(NWK_5)
        ref  = build_split_ref(tree)

        # Perturb leaf 0's edge length
        new_el = tree.edge_len.copy()
        new_el[0] += 1.0
        tree2 = tree.__class__(
            parent=tree.parent, left_child=tree.left_child,
            right_child=tree.right_child, edge_len=new_el,
            names=tree.names, n_nodes=tree.n_nodes, n_leaves=tree.n_leaves,
            root=tree.root, global_leaf_indices=tree.global_leaf_indices,
        )
        rln2 = init_ref_len_by_node(tree2, ref)
        A2 = compute_A(tree2)
        B2 = compute_B(tree2, rln2)
        cv2 = cv_from_scalars(A2, B2, ref.C)
        assert cv2 > 0.5, f"CV should be > 0 after perturbation, got {cv2}"

    def test_incremental_branch_slide(self):
        """
        Simulate branch_slide_device for one leaf and verify the incremental
        update gives the same A, B as a full recompute.
        """
        tree = _make_tree(NWK_6)
        ref  = build_split_ref(tree)
        rln  = init_ref_len_by_node(tree, ref)

        A = compute_A(tree)
        B = compute_B(tree, rln)

        # Slide leaf 0 by +0.05
        k = 0
        old_l = float(tree.edge_len[k])
        new_l = old_l + 0.05

        A_inc = A + new_l**2 - old_l**2
        B_inc = B + (new_l - old_l) * float(rln[k])

        # Full recompute on modified tree
        new_el = tree.edge_len.copy()
        new_el[k] = new_l
        tree2 = tree.__class__(
            parent=tree.parent, left_child=tree.left_child,
            right_child=tree.right_child, edge_len=new_el,
            names=tree.names, n_nodes=tree.n_nodes, n_leaves=tree.n_leaves,
            root=tree.root, global_leaf_indices=tree.global_leaf_indices,
        )
        A2 = compute_A(tree2)
        B2 = compute_B(tree2, rln)  # rln unchanged: clade(k) unchanged

        assert abs(A_inc - A2) < 1e-10, f"A_inc={A_inc}, A2={A2}"
        assert abs(B_inc - B2) < 1e-10, f"B_inc={B_inc}, B2={B2}"

    def test_incremental_branch_scale(self):
        """branch_scale by c: A *= c^2, B *= c."""
        tree = _make_tree(NWK_6)
        ref  = build_split_ref(tree)
        rln  = init_ref_len_by_node(tree, ref)

        A = compute_A(tree)
        B = compute_B(tree, rln)

        c = 1.3
        A_inc = A * c * c
        B_inc = B * c

        # Full recompute
        new_el = tree.edge_len.copy()
        for v in range(tree.n_nodes - 1):
            if math.isfinite(new_el[v]):
                new_el[v] *= c
        tree2 = tree.__class__(
            parent=tree.parent, left_child=tree.left_child,
            right_child=tree.right_child, edge_len=new_el,
            names=tree.names, n_nodes=tree.n_nodes, n_leaves=tree.n_leaves,
            root=tree.root, global_leaf_indices=tree.global_leaf_indices,
        )
        A2 = compute_A(tree2)
        B2 = compute_B(tree2, rln)  # ref_len unchanged after scale

        assert abs(A_inc - A2) < 1e-10, f"A_inc={A_inc}, A2={A2}"
        assert abs(B_inc - B2) < 1e-10, f"B_inc={B_inc}, B2={B2}"


# ---------------------------------------------------------------------------
# Global leaf index invariants


class TestCladeHashGlobalIndex:
    def test_raises_without_global_leaf_indices(self):
        """clade_hash requires global_leaf_indices; raw _parse_newick trees lack it."""
        tree = _parse_newick(NWK_4)
        assert tree.global_leaf_indices is None
        with pytest.raises(ValueError, match="global_leaf_indices"):
            clade_hash(tree, 0)

    def test_leaf_hash_invariant_to_registration_order(self):
        """
        Leaf A registered in different positions in the same TaxonTable gets the
        same global index, so its clade hash is identical across trees.
        """
        tt = TaxonTable()
        # tree1: DFS order A, B, C  →  A is leaf 0 locally
        tree1 = read_tree("((A:0.1,B:0.2):0.3,C:0.4)", tt, from_string=True)
        # tree2: DFS order C, B, A  →  A is leaf 2 locally
        tree2 = read_tree("(C:0.4,(B:0.2,A:0.1):0.3)", tt, from_string=True)

        idx_A1 = list(tree1.names[: tree1.n_leaves]).index("A")
        idx_A2 = list(tree2.names[: tree2.n_leaves]).index("A")
        assert clade_hash(tree1, idx_A1) == clade_hash(tree2, idx_A2)

    def test_internal_clade_hash_invariant_to_dfs_ordering(self):
        """
        An internal clade with leaf content {A, B} gets the same hash regardless
        of whether (A,B) appears as the left or right subtree of the root.
        """
        tt = TaxonTable()
        tree1 = read_tree("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)", tt, from_string=True)
        tree2 = read_tree("((C:0.4,D:0.5):0.6,(A:0.1,B:0.2):0.3)", tt, from_string=True)

        def _find_clade(tree, labels):
            for v in range(tree.n_leaves, tree.n_nodes - 1):
                leaves = _collect_subtree_leaves(
                    v, tree.left_child, tree.right_child, tree.n_leaves
                )
                if {tree.names[l] for l in leaves} == labels:
                    return v
            return None

        ab1 = _find_clade(tree1, {"A", "B"})
        ab2 = _find_clade(tree2, {"A", "B"})
        assert ab1 is not None and ab2 is not None
        assert clade_hash(tree1, ab1) == clade_hash(tree2, ab2)

    def test_distinct_clades_have_distinct_hashes_across_trees(self):
        """Clades with different leaf content must not collide even across trees."""
        tt = TaxonTable()
        tree1 = read_tree("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)", tt, from_string=True)
        tree2 = read_tree("((C:0.4,D:0.5):0.6,(A:0.1,B:0.2):0.3)", tt, from_string=True)

        hashes = set()
        for tree in (tree1, tree2):
            for v in range(tree.n_nodes - 1):
                hashes.add(clade_hash(tree, v))

        # 4-leaf tree has 7 non-root nodes; both trees have the same clades,
        # so the union should also have 7 distinct hashes.
        assert len(hashes) == tree1.n_nodes - 1


# ---------------------------------------------------------------------------
# Cross-gene (cross-ordering) branch-score invariants


class TestCrossBuildSplitRef:
    def test_branch_score_zero_when_same_topology_different_dfs(self):
        """
        init_ref_len_by_node correctly identifies matching clades even when the
        query tree was built from a different Newick ordering than the reference.
        The branch score must be 0 when topology and edge lengths are identical.
        """
        tt = TaxonTable()
        ref   = read_tree("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)", tt, from_string=True)
        query = read_tree("((C:0.4,D:0.5):0.6,(A:0.1,B:0.2):0.3)", tt, from_string=True)
        sr  = build_split_ref(ref)
        rln = init_ref_len_by_node(query, sr)
        cv  = cv_from_scalars(compute_A(query), compute_B(query, rln), sr.C)
        assert cv < 1e-6, f"branch score should be 0 for identical topology/lengths; got {cv:.2e}"

    def test_restriction_invariance_across_genes(self):
        """
        A query tree from gene B (different full taxon set) restricted to shared
        taxa {A,B,C} gives the same branch score as a gene-A query with the same
        topology and edge lengths on those taxa.

        This is the key correctness property of global_leaf_indices: a branch score computed
        from restriction is independent of which gene contributed the query tree.

        Restriction collapses degree-2 internal nodes by summing the removed
        child's parent branch into the surviving child's branch, so both query_A
        and query_B must have the same internal branch on the (C,*) clade for
        their restricted C lengths to agree.
        """
        tt = TaxonTable()
        # Gene A reference (4 taxa)
        ref_full = read_tree(
            "((A:0.15,B:0.25):0.35,(C:0.45,D:0.55):0.65)", tt, from_string=True
        )
        # Gene A query: same 4 taxa, different lengths
        query_A = read_tree(
            "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)", tt, from_string=True
        )
        # Gene B query: 4 taxa, shares {A,B,C} with gene A; E takes D's place.
        # Internal branch for (C,E) is 0.6 (same as query_A's (C,D) branch) so
        # after restriction to {A,B,C}, C's collapsed branch is 0.4+0.6=1.0 in
        # both trees.
        query_B = read_tree(
            "((A:0.1,B:0.2):0.3,(C:0.4,E:0.9):0.6)", tt, from_string=True
        )

        shared = ["A", "B", "C"]
        ref_r = ref_full.restrict(shared)
        qA_r  = query_A.restrict(shared)
        qB_r  = query_B.restrict(shared)

        sr = build_split_ref(ref_r)

        def _branch_score(tree):
            rln = init_ref_len_by_node(tree, sr)
            return cv_from_scalars(compute_A(tree), compute_B(tree, rln), sr.C)

        # qA_r and qB_r have the same topology and edge lengths on {A,B,C},
        # so their branch scores against ref_r must be identical.
        assert abs(_branch_score(qA_r) - _branch_score(qB_r)) < 1e-6

    def test_restriction_branch_score_zero_for_equal_subtree(self):
        """
        Restricting both query and ref to a shared subset gives a branch score of 0 when the
        restricted topologies and edge lengths are identical.

        Restriction collapses degree-2 nodes by summing branch lengths, so the
        internal branch on the (C,*) clade must match between ref and query for
        C's collapsed branch length to agree after pruning.
        """
        tt = TaxonTable()
        # Both trees have the same internal branch (0.6) on the clade containing
        # C and an outgroup taxon (D in ref, E in query).  After pruning D or E,
        # C's collapsed branch is 0.4+0.6=1.0 in both restricted trees.
        ref   = read_tree("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)", tt, from_string=True)
        query = read_tree("((A:0.1,B:0.2):0.3,(C:0.4,E:0.9):0.6)", tt, from_string=True)

        shared = ["A", "B", "C"]
        ref_r   = ref.restrict(shared)
        query_r = query.restrict(shared)

        sr  = build_split_ref(ref_r)
        rln = init_ref_len_by_node(query_r, sr)
        cv  = cv_from_scalars(compute_A(query_r), compute_B(query_r, rln), sr.C)
        assert cv < 1e-6, f"branch score should be 0 for equal restricted trees; got {cv:.2e}"
