"""What the tree distance promises, held to on real data.

The chart is built by treating the distance as a metric and embedding it, so the
properties that licence that are not decoration. A distance that is not
symmetric gives a chart that depends on argument order; one that breaks the
triangle inequality gives anchor geometry with no consistent solution; one whose
double-centered matrix carries negative eigenvalue mass cannot be embedded in a
Euclidean plane at all, and the residual off the anchor plane stops meaning what
it is read as meaning.

Both regimes are covered. Trees over one taxon set are the ordinary case. Trees
over different taxon sets are compared on the taxa each pair shares, so the three
distances of a triangle are read on three different subsets, and none of these
properties is inherited from the one-taxon-set case. They are checked, not
assumed.

Ref: kuhner1994branch (clade branch score).
Ref: robinson1981rf (topological distance).
Ref: gower1966pcoa (a distance matrix is Euclidean when its double-centered
     form is positive semi-definite).
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.constants import METRIC_MIN_SHARED_TAXA
from hifuku.metric.branch_score import CBSMetric, _parts_of, _shared_parts
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_MARKERS = Path(__file__).resolve().parents[1] / "notebooks" / "data" / \
    "ncldv_markers"
MARKERS = ("pATPase-polinto", "rnapol1", "tf2s", "capsid", "dnapol", "vltf3",
           "primase", "rnapol2")

pytestmark = pytest.mark.skipif(
    not (_MARKERS / f"{MARKERS[0]}.faa").exists(),
    reason="NCLDV marker alignments absent")


@pytest.fixture(scope="module")
def differing():
    """Marker trees whose taxon sets differ, so every pair restricts."""
    tt = TaxonTable()
    trees = {n: nj_tree(load_alignment(str(_MARKERS / f"{n}.faa"), tt), tt)
             for n in MARKERS}
    return tt, trees


@pytest.fixture(scope="module")
def one_taxon_set(differing):
    """The same trees cut down to the taxa all of them carry.

    The ordinary case, and the control for the restricted one: any property that
    holds here and fails above is a property restriction breaks.
    """
    tt, trees = differing
    shared = sorted(set.intersection(
        *(set(t.leaf_labels) for t in trees.values())))
    if len(shared) < METRIC_MIN_SHARED_TAXA:
        pytest.skip("the markers share too few taxa for a common set")
    return tt, {n: t.restrict(shared) for n, t in trees.items()}


def distances(trees):
    """Every defined pairwise distance, keyed both ways round."""
    metric = CBSMetric()
    out = {}
    for a, b in itertools.combinations(trees, 2):
        if _shared_parts(trees[a], trees[b]) is None:
            continue
        value = float(metric(trees[a], trees[b])[0])
        out[(a, b)] = out[(b, a)] = value
    return out


class TestTheDistanceIsAMetric:
    """Checked on both regimes, because restriction could break any of them."""

    @pytest.fixture(params=["differing", "one_taxon_set"])
    def trees(self, request, differing, one_taxon_set):
        return (differing if request.param == "differing" else one_taxon_set)[1]

    def test_a_tree_is_at_no_distance_from_itself(self, trees):
        metric = CBSMetric()
        for name, tree in trees.items():
            assert float(metric(tree, tree)[0]) == 0.0, name

    def test_it_reads_the_same_either_way_round(self, trees):
        metric = CBSMetric()
        for a, b in itertools.combinations(trees, 2):
            if _shared_parts(trees[a], trees[b]) is None:
                continue
            forward = float(metric(trees[a], trees[b])[0])
            backward = float(metric(trees[b], trees[a])[0])
            assert forward == backward, (a, b)

    def test_it_is_never_negative_and_never_above_one(self, trees):
        """Both terms are ratios over the same splits, so each lies in [0, 1]."""
        for value in distances(trees).values():
            assert 0.0 <= value <= 1.0

    def test_two_sides_of_a_triangle_are_at_least_the_third(self, trees):
        d = distances(trees)
        checked = 0
        for a, b, c in itertools.combinations(trees, 3):
            if not all(p in d for p in ((a, b), (b, c), (a, c))):
                continue
            for x, y, z in ((a, b, c), (b, a, c), (a, c, b)):
                checked += 1
                assert d[(x, z)] + d[(z, y)] >= d[(x, y)] - 1e-12, (x, y, z)
        assert checked > 0, "no triangle had all three distances"

    def test_the_distances_embed_in_a_euclidean_space(self, trees):
        """No negative eigenvalue mass, which is what the chart needs.

        A squared distance matrix is Euclidean exactly when its double-centered
        form is positive semi-definite.
        """
        names = [n for n in trees
                 if all(_shared_parts(trees[n], trees[m]) is not None
                        for m in trees if m != n)]
        if len(names) < 4:
            pytest.skip("no complete distance matrix over four or more trees")
        d = distances(trees)
        n = len(names)
        squared = np.zeros((n, n))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j:
                    squared[i, j] = d[(a, b)] ** 2
        centering = np.eye(n) - np.ones((n, n)) / n
        gram = -0.5 * centering @ squared @ centering
        eigenvalues = np.linalg.eigvalsh(gram)
        negative = -eigenvalues[eigenvalues < 0].sum()
        positive = eigenvalues[eigenvalues > 0].sum()
        assert negative <= 1e-9 * max(positive, 1e-30), (
            f"negative mass {negative:.3e} against positive {positive:.3e}")


class TestTheRobinsonFouldsTerm:

    def test_it_is_even(self, differing):
        """Two binary trees on one taxon set hold the same number of splits.

        The count is ``|S1| + |S2| - 2 * shared`` with the two counts equal, so
        an odd value means one tree lost a split, which is what a key collision
        does.
        """
        _tt, trees = differing
        for a, b in itertools.combinations(trees, 2):
            parts = _shared_parts(trees[a], trees[b])
            if parts is None:
                continue
            rf = parts[3]
            assert rf % 2 == 0, (a, b, rf)

    def test_it_stays_within_its_maximum(self, differing):
        """The terminal splits always agree, so RF cannot reach 2 (2m - 3)."""
        _tt, trees = differing
        for a, b in itertools.combinations(trees, 2):
            parts = _shared_parts(trees[a], trees[b])
            if parts is None:
                continue
            rf, n_shared = parts[3], parts[4]
            assert 0.0 <= rf <= 2.0 * n_shared - 6.0, (a, b, rf, n_shared)

    def test_a_tree_against_itself_shares_every_split(self, differing):
        _tt, trees = differing
        for name, tree in trees.items():
            parts = _shared_parts(tree, tree)
            assert parts[3] == 0.0, name

    def test_the_restricted_trees_hold_the_splits_a_binary_tree_holds(
            self, differing):
        _tt, trees = differing
        for a, b in itertools.combinations(trees, 2):
            shared = sorted(set(trees[a].leaf_labels)
                            & set(trees[b].leaf_labels))
            if len(shared) < METRIC_MIN_SHARED_TAXA:
                continue
            for name in (a, b):
                restricted = trees[name].restrict(shared)
                assert len(restricted.split_lengths()) == 2 * len(shared) - 3


class TestRestrictionIsWhatItClaims:

    def test_the_pair_reads_the_same_as_the_restricted_pair(self, differing):
        """The comparison on shared taxa equals building both subtrees first.

        This is the definition the device sweep is checked against, so it has to
        be pinned on the host too.
        """
        _tt, trees = differing
        checked = 0
        for a, b in itertools.combinations(trees, 2):
            parts = _shared_parts(trees[a], trees[b])
            if parts is None:
                continue
            shared = sorted(set(trees[a].leaf_labels)
                            & set(trees[b].leaf_labels))
            direct = _parts_of(trees[a].restrict(shared),
                               trees[b].restrict(shared), len(shared))
            assert parts == pytest.approx(direct, rel=1e-12, abs=1e-15), (a, b)
            checked += 1
        assert checked > 0

    def test_an_identical_taxon_set_is_not_restricted_at_all(self, one_taxon_set):
        """No restriction means the reading is exact rather than estimated."""
        _tt, trees = one_taxon_set
        for a, b in itertools.combinations(trees, 2):
            parts = _shared_parts(trees[a], trees[b])
            assert parts is not None
            assert parts[4] == trees[a].n_leaves


class TestTheDistanceDoesNotSeeTheRepresentation:

    def test_rerooting_neither_tree_moves_it(self, differing):
        """A split is a property of the unrooted tree, and so is the distance."""
        from test_metric_representation_invariance import _reroot_variants
        tt, trees = differing
        metric = CBSMetric()
        a, b = MARKERS[0], MARKERS[1]
        want = float(metric(trees[a], trees[b])[0])
        for nwk in _reroot_variants(trees[a], tt)[:4]:
            variant = read_tree(nwk, tt, from_string=True)
            got = float(metric(variant, trees[b])[0])
            assert got == pytest.approx(want, rel=1e-9, abs=1e-12), nwk

    def test_scaling_every_branch_of_one_tree_leaves_the_topology_term(
            self, differing):
        """At full topology weight the branch lengths cannot matter."""
        import copy
        tt, trees = differing
        metric = CBSMetric(w=1.0)
        a, b = MARKERS[0], MARKERS[1]
        want = float(metric(trees[a], trees[b])[0])
        scaled = copy.deepcopy(trees[a])
        scaled.edge_len = scaled.edge_len * 3.7
        assert float(metric(scaled, trees[b])[0]) == pytest.approx(want,
                                                                   rel=1e-12)
