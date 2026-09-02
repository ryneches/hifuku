"""Tree operations hold at the taxon counts a real data set reaches.

A neighbor-joining tree over a few thousand taxa can be almost fully
unbalanced, so its depth grows with the taxon count.  These tests use a
caterpillar tree, which is the deepest shape a given taxon count allows.
"""
import numpy as np
import pytest

from hifuku.tree_io import HifukuTree, _parse_newick


def caterpillar(n: int) -> HifukuTree:
    """A maximally unbalanced tree on *n* leaves, the deepest shape possible."""
    newick = "t0:0.1"
    for i in range(1, n):
        newick = f"({newick},t{i}:0.1)"
    return _parse_newick(newick + ";")


class TestDeepTreeRestriction:
    """``restrict`` holds on a deep tree."""

    def test_restrict_survives_deep_tree(self):
        tree = caterpillar(2339)
        keep = [f"t{i}" for i in range(0, 2339, 2)]
        result = tree.restrict(keep)
        assert result.n_leaves == len(keep)

    def test_restrict_keeps_labels_on_deep_tree(self):
        tree = caterpillar(1500)
        keep = [f"t{i}" for i in range(0, 1500, 3)]
        result = tree.restrict(keep)
        assert sorted(result.leaf_labels) == sorted(keep)

    def test_restrict_sums_edge_lengths_on_deep_tree(self):
        """Each removed degree-2 node adds its edge to the surviving child."""
        tree = caterpillar(1200)
        keep = [f"t{i}" for i in range(0, 1200, 2)]
        result = tree.restrict(keep)
        total = np.nansum(result.edge_len)
        assert np.isfinite(total)
        assert total > 0.0


class TestDeepTreeMoves:
    """The host moves hold on a deep tree.

    The host engine is the reference for the device engine, so it reaches the
    same taxon count.
    """

    def _table(self, tree):
        from hifuku.taxa import TaxonTable
        tt = TaxonTable()
        for label in tree.leaf_labels:
            tt.require(label)
        return tt

    def test_spr_move_survives_deep_tree(self):
        from hifuku.moves import spr_move
        tree = caterpillar(2339)
        rng = np.random.default_rng(0)
        result, _log_hastings = spr_move(tree, self._table(tree), rng)
        assert result.n_leaves == tree.n_leaves

    def test_nni_move_survives_deep_tree(self):
        from hifuku.moves import nni_move
        tree = caterpillar(2339)
        rng = np.random.default_rng(0)
        result, _log_hastings = nni_move(tree, self._table(tree), rng)
        assert result.n_leaves == tree.n_leaves


class TestDeepTreeNodeOrder:
    """The post-order walk holds on a deep tree."""

    def test_compute_node_order_survives_deep_tree(self):
        tree = caterpillar(2339)
        order = tree.compute_node_order()
        assert len(order) == tree.n_nodes - tree.n_leaves - 1
