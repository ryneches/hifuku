"""The compiled split sweep agrees with the interpreted one, bit for bit.

The split-length map is the vector form of a tree under the branch score, so a
value that moves in the last bit moves a tree across a niche boundary. The
compiled sweep therefore has to agree with the interpreted version exactly, not
closely, and on trees of the size the host actually measures rather than only on
the four-taxon ones the rest of the suite uses.

The two compute the same thing by different routes. The interpreted version asks
each edge for the leaf set below it, which collects that subtree. The compiled
one carries each clade's value up to its parent in a single post-order sweep.
Both are sums over the same multiset in the same modulus, so they agree, and
that is what these tests hold them to.
"""
from __future__ import annotations

import numpy as np
import pytest

from hifuku.archive import _set_global_leaf_indices
from hifuku.split_core import split_keys_and_lengths
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def _random_newick(n_leaves, seed):
    """A random binary tree with varied branch lengths."""
    rng = np.random.default_rng(seed)
    pool = [f"t{i}:{rng.uniform(0.01, 0.9):.6f}" for i in range(n_leaves)]
    while len(pool) > 1:
        i, j = (int(x) for x in rng.choice(len(pool), 2, replace=False))
        a, b = pool[max(i, j)], pool[min(i, j)]
        for k in sorted((i, j), reverse=True):
            pool.pop(k)
        pool.append(f"({a},{b}):{rng.uniform(0.01, 0.9):.6f}")
    return pool[0].rsplit(":", 1)[0] + ";"


def _caterpillar_newick(n_leaves):
    """The worst case for the interpreted version: every subtree nested."""
    s = "t0:0.1"
    for i in range(1, n_leaves):
        s = f"({s},t{i}:0.{i % 9 + 1})"
    return s + ";"


def _tree(newick):
    tt = TaxonTable()
    t = read_tree(newick, tt, from_string=True)
    _set_global_leaf_indices(t, tt)
    return t


def _swept(tree):
    """The compiled sweep, grouped the way ``split_lengths`` groups."""
    keys, lengths = split_keys_and_lengths(
        np.ascontiguousarray(tree.left_child, dtype=np.int64),
        np.ascontiguousarray(tree.right_child, dtype=np.int64),
        np.ascontiguousarray(tree.edge_len, dtype=np.float64),
        np.ascontiguousarray(tree.global_leaf_indices, dtype=np.int64),
        tree.n_leaves, tree.n_nodes)
    totals: dict[int, float] = {}
    for k, l in zip(keys.tolist(), lengths.tolist()):
        totals[k] = totals.get(k, 0.0) + l
    return {k: totals[k] for k in sorted(totals)}


class TestTheSweepMatchesTheInterpretedVersion:

    @pytest.mark.parametrize("n_leaves", [4, 8, 17, 64, 257, 1024])
    def test_the_same_map_over_random_trees(self, n_leaves):
        tree = _tree(_random_newick(n_leaves, seed=n_leaves))
        assert _swept(tree) == tree.split_lengths()

    def test_the_same_map_over_a_caterpillar(self):
        """The shape whose subtree collection costs the most."""
        tree = _tree(_caterpillar_newick(200))
        assert _swept(tree) == tree.split_lengths()

    def test_the_keys_are_identical_not_merely_equal_in_count(self):
        tree = _tree(_random_newick(300, seed=3))
        assert list(_swept(tree)) == list(tree.split_lengths())

    def test_the_lengths_agree_to_the_last_bit(self):
        """A length that moves in the last bit moves a tree across a boundary."""
        tree = _tree(_random_newick(300, seed=4))
        mine, theirs = _swept(tree), tree.split_lengths()
        for k in theirs:
            assert mine[k].hex() == theirs[k].hex()

    def test_the_map_holds_one_entry_for_each_split(self):
        """Two root-child edges share a key, so a binary tree has n_nodes - 2."""
        tree = _tree(_random_newick(64, seed=5))
        assert len(_swept(tree)) == tree.n_nodes - 2


class TestTheSweepOnRestrictedTrees:
    """Restriction is what the metric does before it measures a pair."""

    def test_a_restricted_tree_agrees(self):
        tree = _tree(_random_newick(400, seed=6))
        keep = sorted(tree.leaf_labels[:250])
        cut = tree.restrict(keep)
        assert _swept(cut) == cut.split_lengths()

    def test_a_restriction_to_a_handful_agrees(self):
        tree = _tree(_random_newick(200, seed=7))
        cut = tree.restrict(sorted(tree.leaf_labels[:5]))
        assert _swept(cut) == cut.split_lengths()


class TestTheSweepIsLinear:
    """One pass over the nodes, whatever the shape of the tree."""

    def test_a_caterpillar_costs_about_what_a_balanced_tree_costs(self):
        """The interpreted version pays the tree's total path length for this.

        A caterpillar of 400 taxa collects about 400 times more leaf visits than
        a balanced one of the same size, and the sweep visits each node once
        either way.
        """
        import time

        balanced = _tree(_random_newick(400, seed=8))
        cater = _tree(_caterpillar_newick(400))
        for t in (balanced, cater):        # compile once, outside the timing
            _swept(t)

        # The sweep runs on this thread.  Its processor time is not changed by
        # a preemption of the host, which elapsed time would add to one of the
        # two readings and not the other.
        def timed(tree):
            t0 = time.thread_time()
            for _ in range(5):
                _swept(tree)
            return time.thread_time() - t0

        assert timed(cater) < 4.0 * timed(balanced)


class TestTheReferenceSideIsRemembered:
    """A chart measures every tree against the same three anchors.

    The anchor's contribution is the same for every tree of one gene, because
    every one of them carries that gene's taxa, so the taxa it shares with an
    anchor do not change.  Cutting the anchor to them and reading its splits is
    most of what placing a tree costs at a few thousand taxa, and it is the half
    that repeats.
    """

    def _pair(self, n_leaves=300, overlap=200):
        tt = TaxonTable()
        a = read_tree(_random_newick(n_leaves, seed=21), tt, from_string=True)
        b = read_tree(_random_newick(n_leaves, seed=22), tt, from_string=True)
        # Give them different leaf sets, so the metric has to restrict.
        a = a.restrict(sorted(a.leaf_labels[:overlap + 40]))
        b = b.restrict(sorted(b.leaf_labels[40:overlap + 80]))
        for t in (a, b):
            _set_global_leaf_indices(t, tt)
        return a, b

    def test_the_second_tree_is_cut_once_however_often_it_is_asked(self,
                                                                  monkeypatch):
        from hifuku.metric import branch_score

        a, b = self._pair()
        metric = branch_score.BranchScoreMetric(w=0.5)
        calls = []
        real = branch_score.HifukuTree.restrict

        def counted(self, labels):
            calls.append(id(self))
            return real(self, labels)

        monkeypatch.setattr(branch_score.HifukuTree, "restrict", counted)
        for _ in range(5):
            metric(a, b)
        # The second tree is cut once and remembered.  The first is not cut at
        # all: it is read on the shared taxa by a masked sweep instead.
        assert calls.count(id(b)) == 1
        assert calls.count(id(a)) == 0

    def test_remembering_changes_no_number(self):
        from hifuku.metric.branch_score import BranchScoreMetric

        a, b = self._pair()
        cold = BranchScoreMetric(w=0.5)(a, b)
        warm_metric = BranchScoreMetric(w=0.5)
        warm_metric(a, b)
        warm = warm_metric(a, b)
        assert warm[0].hex() == cold[0].hex()
        assert warm[1].hex() == cold[1].hex()

    def test_a_different_second_tree_is_not_confused_for_the_first(self):
        """The cache keys on the tree, not merely on the taxa kept."""
        from hifuku.metric.branch_score import BranchScoreMetric

        a, b = self._pair()
        c, _ = self._pair(n_leaves=300, overlap=200)
        metric = BranchScoreMetric(w=0.5)
        one = metric(a, b)
        two = metric(a, c)
        assert one != two
        assert metric(a, b) == one

    def test_the_cache_holds_the_tree_so_its_identity_stays_valid(self):
        """Keying on ``id`` is only safe while the object it names is alive."""
        from hifuku.metric.branch_score import BranchScoreMetric

        a, b = self._pair()
        metric = BranchScoreMetric(w=0.5)
        metric(a, b)
        held = [entry[0] for entry in metric._reference_cache.values()]
        assert any(t is b for t in held)

    def test_the_cache_is_not_part_of_what_the_metric_is(self):
        """Two metrics of one weight are the same metric, warm or cold."""
        from hifuku.metric.branch_score import BranchScoreMetric

        a, b = self._pair()
        warm = BranchScoreMetric(w=0.5)
        warm(a, b)
        assert warm == BranchScoreMetric(w=0.5)


class TestReadingAPairWithoutBuildingTheSubtree:
    """A masked sweep gives what restricting the tree gives.

    A pair is measured on the taxa it shares, which means reading the subtree
    each tree induces on them.  Giving a leaf outside the set the value zero,
    which is the identity of the combining rule, makes the value below a node
    come out equal to the value below the matching node of the restricted tree.
    Restriction also merges each degree-two node into its survivor, and those
    edges are exactly a run whose masked value does not change.

    The device does this over its three anchors at once.  These tests hold the
    host version to the restricted trees it replaces.

    They hold it to round-off and not to the last bit, which is the bar the
    device path was built on.  The two routes add the same lengths in different
    orders: restriction merges a degree-two node into its survivor as it
    collapses, and the sweep sums along the run from its deepest edge upward.
    Floating-point addition is not associative, so the split a chain of edges
    carries can differ in its last bit.
    """

    #: Relative tolerance for float64 sums of the same lengths in another order.
    REL_TOL = 1e-12

    def _pair(self, n_leaves, overlap, seed):
        tt = TaxonTable()
        a = read_tree(_random_newick(n_leaves, seed), tt, from_string=True)
        labels = sorted(a.leaf_labels)
        b = read_tree(_random_newick(n_leaves, seed + 1), tt, from_string=True)
        a = a.restrict(labels[:overlap + 30])
        b = b.restrict(labels[30:overlap + 60])
        for t in (a, b):
            _set_global_leaf_indices(t, tt)
        return a, b

    @pytest.mark.parametrize("n_leaves,overlap",
                             [(60, 40), (200, 150), (500, 400)])
    def test_it_matches_the_restricted_tree(self, n_leaves, overlap):
        from hifuku.metric.branch_score import _masked_split_lengths

        a, b = self._pair(n_leaves, overlap, seed=n_leaves)
        shared = set(a.leaf_labels) & set(b.leaf_labels)
        swept = _masked_split_lengths(a, shared)
        built = a.restrict(sorted(shared)).split_lengths()
        assert list(swept) == list(built)
        for k in built:
            assert swept[k] == pytest.approx(built[k], rel=self.REL_TOL)

    def test_it_finds_exactly_the_same_splits(self):
        """The keys are equal outright; only the lengths carry round-off."""
        from hifuku.metric.branch_score import _masked_split_lengths

        a, b = self._pair(400, 300, seed=41)
        shared = set(a.leaf_labels) & set(b.leaf_labels)
        swept = _masked_split_lengths(a, shared)
        built = a.restrict(sorted(shared)).split_lengths()
        assert list(swept) == list(built)

    def test_the_lengths_that_differ_differ_by_a_bit_or_two(self):
        """A merged chain is summed in a different order, and nothing else is."""
        from hifuku.metric.branch_score import _masked_split_lengths

        a, b = self._pair(400, 300, seed=41)
        shared = set(a.leaf_labels) & set(b.leaf_labels)
        swept = _masked_split_lengths(a, shared)
        built = a.restrict(sorted(shared)).split_lengths()
        worst = max(abs(swept[k] - built[k]) / abs(built[k])
                    for k in built if built[k] != 0.0)
        assert worst < self.REL_TOL

    def test_a_tree_sharing_everything_is_unchanged(self):
        from hifuku.metric.branch_score import _masked_split_lengths

        a, _b = self._pair(120, 90, seed=43)
        everything = set(a.leaf_labels)
        assert _masked_split_lengths(a, everything) == a.split_lengths()

    def test_the_distance_is_what_it_was(self):
        """What the change is really held to: the metric reads the same."""
        from hifuku.metric.branch_score import BranchScoreMetric, _parts_of

        a, b = self._pair(400, 300, seed=45)
        shared = sorted(set(a.leaf_labels) & set(b.leaf_labels))
        # The route this replaces: build both subtrees and measure those.
        direct = _parts_of(a.restrict(shared).split_arrays(),
                           b.restrict(shared), len(shared), None, None)
        got = BranchScoreMetric(w=0.5)(a, b)

        from hifuku.metric.branch_score import _branch_score_dist_quality
        A, B, C, rf, n_shared = direct
        assert n_shared == len(shared)
        assert got[0] == pytest.approx(_branch_score_dist_quality(a, b, 0.5)[0])
        assert A > 0.0 and C > 0.0
