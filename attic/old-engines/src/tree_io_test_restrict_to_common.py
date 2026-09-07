"""Trees compare on the taxa they share.

A marker gene is absent from some genomes, so two gene trees over one genome
set rarely hold the same taxa.  A split key covers the whole taxon set of its
own tree, so two trees that differ by even one taxon share almost no keys.  The
branch score then reads as saturation on trees that agree.

``restrict_to_common`` cuts a group of trees down to the taxa they all hold.
Every tree in the result then keys its splits over one taxon set.
"""
import numpy as np
import pytest

from hifuku.metric.branch_score import _cbs_dist_quality
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree, restrict_to_common


def balanced_newick(n: int, rng) -> str:
    """A balanced binary tree on *n* taxa, with varied edge lengths."""
    nodes = [f"t{i}:{rng.uniform(0.05, 0.5):.6f}" for i in range(n)]
    while len(nodes) > 1:
        nxt = []
        for i in range(0, len(nodes) - 1, 2):
            nxt.append(f"({nodes[i]},{nodes[i + 1]}):{rng.uniform(0.05, 0.5):.6f}")
        if len(nodes) % 2:
            nxt.append(nodes[-1])
        nodes = nxt
    return nodes[0].rsplit(":", 1)[0] + ";"


@pytest.fixture
def variants():
    """One tree, cut four ways, each missing a different tenth of the taxa."""
    rng = np.random.default_rng(7)
    tt = TaxonTable()
    base = read_tree(balanced_newick(64, rng), tt, from_string=True)
    labels = base.leaf_labels
    out = []
    for k in range(4):
        drop = set(labels[k::10])
        out.append(base.restrict([x for x in labels if x not in drop]))
    return out


class TestRestrictToCommon:

    def test_all_trees_share_one_leaf_set(self, variants):
        result = restrict_to_common(variants)
        sets = [set(t.leaf_labels) for t in result]
        assert all(s == sets[0] for s in sets)

    def test_leaf_set_is_the_intersection(self, variants):
        expected = set(variants[0].leaf_labels)
        for t in variants[1:]:
            expected &= set(t.leaf_labels)
        result = restrict_to_common(variants)
        assert set(result[0].leaf_labels) == expected

    def test_global_leaf_indices_survive(self, variants):
        result = restrict_to_common(variants)
        for t in result:
            assert t.global_leaf_indices is not None
            assert (t.global_leaf_indices[:t.n_leaves] >= 0).all()

    def test_restricting_a_pair_first_does_not_move_the_answer(self, variants):
        """The metric cuts a pair to its shared taxa on its own.

        A caller that restricts the pair beforehand must therefore read the same
        distance and the same quality. This function earns its place on groups
        larger than a pair, where every tree is cut to one taxon set and the
        whole group then sits in one space.
        """
        direct = _cbs_dist_quality(variants[0], variants[1])
        pair = restrict_to_common([variants[0], variants[1]])
        prerestricted = _cbs_dist_quality(pair[0], pair[1])
        assert direct[0] == pytest.approx(prerestricted[0], abs=1e-12)
        assert direct[1] == pytest.approx(prerestricted[1], abs=1e-12)

    def test_cuts_of_one_tree_agree_on_what_they_share(self, variants):
        """The four trees are one tree, so on shared taxa they agree exactly."""
        distance, quality = _cbs_dist_quality(variants[0], variants[1])
        assert distance == pytest.approx(0.0, abs=1e-9)
        assert quality > 0.99

    def test_distance_is_zero_between_cuts_of_one_tree(self, variants):
        result = restrict_to_common(variants)
        distance = _cbs_dist_quality(result[0], result[1])[0]
        assert distance == pytest.approx(0.0, abs=1e-9)

    def test_identical_leaf_sets_pass_through(self):
        rng = np.random.default_rng(3)
        tt = TaxonTable()
        tree = read_tree(balanced_newick(16, rng), tt, from_string=True)
        result = restrict_to_common([tree, tree])
        assert set(result[0].leaf_labels) == set(tree.leaf_labels)

    def test_empty_intersection_raises(self):
        rng = np.random.default_rng(5)
        tt = TaxonTable()
        base = read_tree(balanced_newick(16, rng), tt, from_string=True)
        labels = base.leaf_labels
        first = base.restrict(labels[:8])
        second = base.restrict(labels[8:])
        with pytest.raises(ValueError):
            restrict_to_common([first, second])
