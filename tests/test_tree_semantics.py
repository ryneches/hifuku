"""
Tests: HifukuTree core invariants (quarimo node-index layout, names array,
child/parent structure, node_order, global_leaf_indices).

Motivation
----------
A bug shipped where ``len(tree.names)`` was mistaken for the taxon count.
``names`` has length ``n_nodes`` (leaves plus internal nodes, with ``""``
for internals), so ``len(names) != n_taxa`` whenever the tree has internal
nodes. This suite locks down that distinction and the surrounding node-index
layout so the same confusion is caught by CI, not by a downstream count-off
bug.

Trees are built with ``read_tree`` on a shared ``TaxonTable``, mirroring how
the rest of the codebase constructs ``HifukuTree`` instances.
"""

import math

import numpy as np
import pytest

from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree

# ---------------------------------------------------------------------------
# Newick test strings

NWK_4TAX = "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)"
NWK_8TAX = (
    "(((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1):0.1,"
    "((E:0.1,F:0.1):0.1,(G:0.1,H:0.1):0.1):0.1)"
)
NWK_POLY4 = "(A,B,C,D);"  # star polytomy: binarised on parse

# (case id, newick, expected n_leaves, expected had_multifurcations)
TREE_CASES = [
    ("4taxon_balanced", NWK_4TAX, 4, False),
    ("8taxon_balanced", NWK_8TAX, 8, False),
    ("4taxon_polytomy", NWK_POLY4, 4, True),
]
CASE_IDS = [c[0] for c in TREE_CASES]


def _read(newick: str, taxon_table: TaxonTable | None = None) -> tuple[HifukuTree, TaxonTable]:
    """Parse *newick* with read_tree on a (possibly shared) TaxonTable."""
    tt = taxon_table if taxon_table is not None else TaxonTable()
    tree = read_tree(newick, tt, from_string=True)
    return tree, tt


# ---------------------------------------------------------------------------
# 1. Node / leaf / taxa counts

class TestNodeLeafTaxaCounts:

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_fully_binarized_node_count(self, case_id, newick, n_leaves, had_poly):
        # Parsing always yields a strictly binary tree (polytomies are
        # binarised), so the standard binary-tree node count holds.
        tree, _ = _read(newick)
        assert tree.n_nodes == 2 * tree.n_leaves - 1
        assert tree.n_leaves == n_leaves

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_root_is_last_node_index(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        assert tree.root == tree.n_nodes - 1

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_n_taxa_equals_n_leaves(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        assert tree.n_taxa == tree.n_leaves
        assert tree.n_taxa == n_leaves

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_had_multifurcations_flag(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        assert tree.had_multifurcations == had_poly

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_len_names_is_n_nodes_not_n_taxa(self, case_id, newick, n_leaves, had_poly):
        # THE FOOTGUN this suite exists to catch: `names` carries one entry
        # per node (leaves AND internals, "" for internals), so its length
        # is n_nodes, not the taxon count. Any code that does
        # `len(tree.names)` expecting a taxon count is wrong whenever the
        # tree has internal nodes (i.e. whenever n_nodes > n_leaves, which
        # is true for every non-trivial tree).
        tree, _ = _read(newick)
        assert len(tree.names) == tree.n_nodes
        assert len(tree.names) != tree.n_leaves

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_correct_taxon_count_sources(self, case_id, newick, n_leaves, had_poly):
        # The CORRECT ways to get the taxon count: n_leaves, n_taxa, or
        # len(leaf_labels). All three agree; none of them is len(names).
        tree, _ = _read(newick)
        assert tree.n_leaves == n_leaves
        assert tree.n_taxa == n_leaves
        assert len(tree.leaf_labels) == n_leaves


# ---------------------------------------------------------------------------
# 2. names array layout

class TestNamesLayout:

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_leaf_names_are_nonempty(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        for i in range(tree.n_leaves):
            assert tree.names[i] != ""

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_internal_names_are_empty(self, case_id, newick, n_leaves, had_poly):
        # Internal nodes (including the root) carry no taxon label.
        tree, _ = _read(newick)
        for i in range(tree.n_leaves, tree.n_nodes):
            assert tree.names[i] == ""

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_leaf_labels_is_names_prefix(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        assert tree.leaf_labels == tree.names[: tree.n_leaves]

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_leaf_labels_are_unique(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        labels = tree.leaf_labels
        assert len(labels) == len(set(labels))


# ---------------------------------------------------------------------------
# 3. quarimo index layout

class TestQuarimoIndexLayout:

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_leaves_occupy_low_indices(self, case_id, newick, n_leaves, had_poly):
        # Leaves: 0 .. n_leaves-1. left_child == -1 characterises a leaf;
        # cross-checked against the index range here.
        tree, _ = _read(newick)
        for i in range(tree.n_leaves):
            assert int(tree.left_child[i]) == -1
            assert int(tree.right_child[i]) == -1

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_non_root_internals_occupy_middle_indices(self, case_id, newick, n_leaves, had_poly):
        # Non-root internals: n_leaves .. n_nodes-2.
        tree, _ = _read(newick)
        for i in range(tree.n_leaves, tree.n_nodes - 1):
            assert int(tree.left_child[i]) >= 0
            assert int(tree.right_child[i]) >= 0
            assert i != tree.root

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_root_occupies_last_index(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        assert tree.root == tree.n_nodes - 1
        assert int(tree.left_child[tree.root]) >= 0
        assert int(tree.right_child[tree.root]) >= 0


# ---------------------------------------------------------------------------
# 4. child / parent structure

class TestChildParentStructure:

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_leaves_have_no_children(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        for i in range(tree.n_leaves):
            assert int(tree.left_child[i]) == -1
            assert int(tree.right_child[i]) == -1

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_internal_nodes_have_both_children(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        for i in range(tree.n_leaves, tree.n_nodes):
            assert int(tree.left_child[i]) >= 0
            assert int(tree.right_child[i]) >= 0

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_root_has_no_parent(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        assert int(tree.parent[tree.root]) == -1

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_non_root_nodes_have_a_parent(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        for i in range(tree.n_nodes):
            if i == tree.root:
                continue
            assert int(tree.parent[i]) >= 0

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_parent_lists_node_as_a_child(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        for i in range(tree.n_nodes):
            if i == tree.root:
                continue
            p = int(tree.parent[i])
            children = (int(tree.left_child[p]), int(tree.right_child[p]))
            assert i in children


# ---------------------------------------------------------------------------
# 5. node_order (Felsenstein post-order traversal)

class TestNodeOrder:

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_node_order_length_is_non_root_internal_count(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        assert tree.node_order is not None
        assert len(tree.node_order) == tree.n_nodes - tree.n_leaves - 1

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_node_order_entries_are_internal_non_root(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        for node in tree.node_order:
            node = int(node)
            assert tree.n_leaves <= node < tree.n_nodes - 1

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_node_order_is_post_order(self, case_id, newick, n_leaves, had_poly):
        # Post-order: every node must appear before its parent, whenever
        # that parent itself is a non-root internal present in node_order.
        # (Children of the root are excluded from node_order by definition,
        # so there is nothing to check for them beyond membership.)
        tree, _ = _read(newick)
        position = {int(node): pos for pos, node in enumerate(tree.node_order)}
        for node in tree.node_order:
            node = int(node)
            parent = int(tree.parent[node])
            if parent in position:
                assert position[node] < position[parent]

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_node_order_matches_compute_node_order(self, case_id, newick, n_leaves, had_poly):
        # read_tree populates node_order via compute_node_order at parse
        # time; recomputing it from the structural arrays must agree.
        tree, _ = _read(newick)
        recomputed = tree.compute_node_order()
        assert list(tree.node_order) == list(recomputed)


# ---------------------------------------------------------------------------
# 6. global_leaf_indices (TaxonTable integration)

class TestGlobalLeafIndices:

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_shape_is_n_nodes(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        assert tree.global_leaf_indices is not None
        assert tree.global_leaf_indices.shape == (tree.n_nodes,)

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_internal_entries_are_minus_one(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        for i in range(tree.n_leaves, tree.n_nodes):
            assert int(tree.global_leaf_indices[i]) == -1

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_leaf_entries_match_taxon_table_index(self, case_id, newick, n_leaves, had_poly):
        tree, tt = _read(newick)
        for i in range(tree.n_leaves):
            expected = tt.index_of(tree.names[i])
            assert int(tree.global_leaf_indices[i]) == expected

    def test_shared_taxon_table_maps_same_label_to_same_global_index(self):
        # Two different trees sharing one TaxonTable must agree on the
        # global index for any taxon label they have in common: the whole
        # point of global_leaf_indices is a namespace shared across trees.
        tt = TaxonTable()
        tree1, _ = _read(NWK_4TAX, taxon_table=tt)
        tree2, _ = _read(NWK_8TAX, taxon_table=tt)  # shares A, B, C, D with tree1

        def _global_index_of(tree: HifukuTree, label: str) -> int:
            i = tree.leaf_labels.index(label)
            return int(tree.global_leaf_indices[i])

        for label in ("A", "B", "C", "D"):
            assert _global_index_of(tree1, label) == _global_index_of(tree2, label)


# ---------------------------------------------------------------------------
# 7. as_newick round trip

class TestAsNewickRoundTrip:

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_round_trip_preserves_leaf_label_set(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        reparsed, _ = _read(tree.as_newick())
        assert set(reparsed.leaf_labels) == set(tree.leaf_labels)

    @pytest.mark.parametrize("case_id,newick,n_leaves,had_poly", TREE_CASES, ids=CASE_IDS)
    def test_round_trip_preserves_n_leaves(self, case_id, newick, n_leaves, had_poly):
        tree, _ = _read(newick)
        reparsed, _ = _read(tree.as_newick())
        assert reparsed.n_leaves == tree.n_leaves
