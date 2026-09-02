"""The tree distance reads dissimilarity, not the size of the comparison.

A tree is a vector of split lengths, and the branch score is the squared
distance between two such vectors (kuhner1994branch, equation 1). That sum runs
over the splits of one leaf set, so it grows with the taxon count: an induced
subtree on m taxa carries 2m-3 splits. Two pairs compared over different taxon
counts are then not on one scale.

Both terms of the new distance are ratios of such sums, so the taxon count
cancels. The branch term is the squared distance between the two split-length
vectors after each is scaled to unit length, and the topology term is the
fraction of splits that differ.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from hifuku.metric.branch_score import CBSMetric
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def random_newick(labels, rng, scale=1.0):
    nodes = [f"{x}:{rng.uniform(0.05, 0.5) * scale:.6f}" for x in labels]
    while len(nodes) > 1:
        i = rng.integers(0, len(nodes) - 1)
        a, b = nodes.pop(i), nodes.pop(i)
        nodes.insert(i, f"({a},{b}):{rng.uniform(0.05, 0.5) * scale:.6f}")
    return nodes[0].rsplit(":", 1)[0] + ";"


def tree_on(labels, rng, tt, scale=1.0):
    return read_tree(random_newick(list(labels), rng, scale), tt, from_string=True)


@pytest.fixture
def pair():
    """Two trees over 400 shared taxa, from which subsets can be cut."""
    rng = np.random.default_rng(5)
    tt = TaxonTable()
    labels = [f"t{i:04d}" for i in range(400)]
    return tree_on(labels, rng, tt), tree_on(labels, rng, tt), labels


class TestTheDistanceDoesNotTrackTheTaxonCount:

    def test_distance_holds_as_the_shared_taxa_grow(self, pair):
        """The same two trees, cut to nested subsets, read one distance.

        The branch score alone grows about 15-fold over this range.
        """
        a, b, labels = pair
        m = CBSMetric(w=0.5)
        got = [m(a.restrict(labels[:n]), b.restrict(labels[:n]))[0]
               for n in (50, 100, 200, 400)]
        assert max(got) / min(got) < 1.25, f"distance drifted with size: {got}"

    def test_distance_ignores_a_rescaling_of_branch_lengths(self):
        """Doubling every branch of one tree is not a change in topology."""
        rng = np.random.default_rng(11)
        tt = TaxonTable()
        labels = [f"t{i:03d}" for i in range(60)]
        a = tree_on(labels, rng, tt)
        b = tree_on(labels, rng, tt)
        b_scaled = read_tree(b.as_newick(), TaxonTable(), from_string=True)
        b_scaled.edge_len = b_scaled.edge_len * 3.0
        b_scaled.global_leaf_indices = b.global_leaf_indices
        m = CBSMetric(w=0.0)          # branch term only
        assert m(a, b)[0] == pytest.approx(m(a, b_scaled)[0], rel=1e-6)


class TestTreesWithDifferentTaxa:

    def test_trees_are_compared_on_the_taxa_they_share(self):
        """One tree, cut two ways, agrees with itself on the shared taxa."""
        rng = np.random.default_rng(7)
        tt = TaxonTable()
        labels = [f"t{i:03d}" for i in range(80)]
        base = tree_on(labels, rng, tt)
        first = base.restrict([x for x in labels if x not in set(labels[0::10])])
        second = base.restrict([x for x in labels if x not in set(labels[5::10])])
        m = CBSMetric(w=0.5)
        assert m(first, second)[0] == pytest.approx(0.0, abs=1e-9)

    def test_quality_reports_agreement_on_the_shared_taxa(self):
        rng = np.random.default_rng(7)
        tt = TaxonTable()
        labels = [f"t{i:03d}" for i in range(80)]
        base = tree_on(labels, rng, tt)
        first = base.restrict([x for x in labels if x not in set(labels[0::10])])
        second = base.restrict([x for x in labels if x not in set(labels[5::10])])
        assert CBSMetric(w=0.5)(first, second)[1] > 0.99


class TestAPairWithTooFewSharedTaxa:

    def _two(self, n_shared):
        rng = np.random.default_rng(3)
        tt = TaxonTable()
        left = [f"a{i:03d}" for i in range(60)]
        right = [f"b{i:03d}" for i in range(60)]
        shared = [f"s{i:03d}" for i in range(n_shared)]
        return tree_on(left + shared, rng, tt), tree_on(right + shared, rng, tt)

    def test_no_shared_taxa_gives_no_distance(self):
        a, b = self._two(0)
        assert math.isnan(CBSMetric(w=0.5)(a, b)[0])

    def test_too_few_shared_taxa_gives_no_distance(self):
        a, b = self._two(6)
        assert math.isnan(CBSMetric(w=0.5)(a, b)[0])

    def test_enough_shared_taxa_gives_a_distance(self):
        a, b = self._two(60)
        assert math.isfinite(CBSMetric(w=0.5)(a, b)[0])

    def test_the_shared_count_is_reported(self):
        a, b = self._two(40)
        assert CBSMetric(w=0.5).shared_taxa(a, b) == 40


class TestTheDistanceIsBounded:

    def test_both_terms_stay_within_one(self):
        rng = np.random.default_rng(2)
        tt = TaxonTable()
        labels = [f"t{i:03d}" for i in range(40)]
        vals = []
        for _ in range(20):
            a, b = tree_on(labels, rng, tt), tree_on(labels, rng, tt)
            vals.append(CBSMetric(w=0.5)(a, b)[0])
        assert 0.0 <= min(vals) and max(vals) <= 1.0, f"out of range: {vals}"

    def test_a_tree_is_at_no_distance_from_itself(self):
        rng = np.random.default_rng(4)
        tt = TaxonTable()
        labels = [f"t{i:03d}" for i in range(40)]
        a = tree_on(labels, rng, tt)
        assert CBSMetric(w=0.5)(a, a)[0] == pytest.approx(0.0, abs=1e-12)


class TestOneLeafSetStaysEuclidean:

    def test_no_negative_eigenvalue_mass_on_a_shared_leaf_set(self):
        rng = np.random.default_rng(9)
        tt = TaxonTable()
        labels = [f"t{i:03d}" for i in range(60)]
        trees = [tree_on(labels, rng, tt) for _ in range(8)]
        m = CBSMetric(w=0.5)
        n = len(trees)
        D2 = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                D2[i, j] = D2[j, i] = m(trees[i], trees[j])[0] ** 2
        J = np.eye(n) - np.ones((n, n)) / n
        ev = np.linalg.eigvalsh(-0.5 * J @ D2 @ J)
        assert -ev.min() / ev.max() < 1e-12
