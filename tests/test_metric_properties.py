"""The properties that let a set of tree distances become a chart.

A chart is a set of trees placed in the plane by their distances to three
anchors. That construction is not free: it assumes things about the distance,
and each assumption rests on a different result. This file states them in the
order the construction needs them, and each test names what breaks without it.

**The distance is a metric.** Non-negative and bounded, zero from a tree to
itself, the same either way round, and no shorter than a detour. Symmetry
failing gives a chart that depends on argument order. The triangle inequality
failing gives anchor geometry with no consistent solution.

**A real configuration exists.** Gower's section 3 gives the condition: a
distance matrix is realized by points in Euclidean space exactly when its
double-centered form is positive semi-definite. Where two or more roots are
negative, no real configuration reproduces the distances, and a chart built
anyway carries imaginary coordinate axes. Both terms of this metric are squared
Euclidean distances, so their non-negative combination is too and the condition
holds by construction. A measured zero therefore confirms the implementation
rather than reporting a fact about the data.

**The distance reads dissimilarity, not the size of the comparison.** The branch
score is a sum over the splits of one leaf set (kuhner1994branch, equation 1),
and a tree on m taxa carries 2m-3 of them, so the raw score grows with the taxon
count. Both terms here are ratios of such sums, so the count cancels and two
pairs over different taxon counts land on one scale.

**The distance is of the tree, not of how the tree is written.** A split is a
property of the unrooted tree, so rerooting cannot move a distance.

**Restriction is what it claims.** Trees over different taxon sets are compared
on the taxa each pair shares, and reading the pair must equal building both
induced subtrees first. This is the definition the device sweep is checked
against, so it is pinned on the host too.

Every property is asked of three regimes. Marker trees whose taxon sets differ
are the case restriction could break; the same markers cut to their common taxa
are the control, because a property that holds there and fails above is a
property restriction breaks; and synthetic trees over one label set give exact
arithmetic where real data gives only tolerances. None of these properties is
inherited from one regime by another, so none is assumed.

Where a distance is undefined rather than merely large is a separate question,
and ``test_undefined_distance_refused`` holds it.

Ref: kuhner1994branch (branch score distance, equation 1).
Ref: robinson1981rf (topological distance).
Ref: gower1966pcoa (section 3: a real configuration exists exactly when the
     double-centered matrix is positive semi-definite).
"""
from __future__ import annotations

import copy
import itertools
from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.constants import METRIC_MIN_SHARED_TAXA
from hifuku.metric.branch_score import BranchScoreMetric, _parts_of, _shared_parts
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_MARKERS = Path(__file__).resolve().parents[1] / "notebooks" / "data" / \
    "ncldv_markers"
MARKERS = ("pATPase-polinto", "rnapol1", "tf2s", "capsid", "dnapol", "vltf3",
           "primase", "rnapol2")

#: The endpoints and the interior of the weight that mixes the two terms.  At
#: 0 the distance is the branch score alone, at 1 the Robinson-Foulds term
#: alone, and a property that holds at both endpoints need not hold between
#: them, because the mixture is what the chart actually reads.
WEIGHTS = (0.0, 0.5, 1.0)

REGIMES = ("markers_differing", "markers_common", "synthetic")


# ---- the three regimes -----------------------------------------------------

def _random_newick(labels, rng, scale=1.0):
    nodes = [f"{x}:{rng.uniform(0.05, 0.5) * scale:.6f}" for x in labels]
    while len(nodes) > 1:
        i = rng.integers(0, len(nodes) - 1)
        a, b = nodes.pop(i), nodes.pop(i)
        nodes.insert(i, f"({a},{b}):{rng.uniform(0.05, 0.5) * scale:.6f}")
    return nodes[0].rsplit(":", 1)[0] + ";"


def tree_on(labels, rng, tt, scale=1.0):
    """A random tree over ``labels``, in the namespace ``tt``."""
    return read_tree(_random_newick(list(labels), rng, scale), tt,
                     from_string=True)


@pytest.fixture(scope="module")
def markers_differing():
    """Marker trees whose taxon sets differ, so every pair restricts."""
    if not (_MARKERS / f"{MARKERS[0]}.faa").exists():
        pytest.skip("NCLDV marker alignments absent")
    tt = TaxonTable()
    trees = {n: nj_tree(load_alignment(str(_MARKERS / f"{n}.faa"), tt), tt)
             for n in MARKERS}
    return tt, trees


@pytest.fixture(scope="module")
def markers_common(markers_differing):
    """The same trees cut to the taxa all of them carry.

    The control for the restricted case: a property that holds here and fails
    above is a property restriction breaks.
    """
    tt, trees = markers_differing
    shared = sorted(set.intersection(
        *(set(t.leaf_labels) for t in trees.values())))
    if len(shared) < METRIC_MIN_SHARED_TAXA:
        pytest.skip("the markers share too few taxa for a common set")
    return tt, {n: t.restrict(shared) for n, t in trees.items()}


@pytest.fixture(scope="module")
def synthetic():
    """Random trees over one label set, where the arithmetic is exact.

    A tree estimated from an alignment only supports tolerances, because its
    branch lengths come from that estimate.  These are written and read back, so
    a distance that should be exactly zero can be required to be exactly zero.
    """
    rng = np.random.default_rng(2)
    tt = TaxonTable()
    labels = [f"t{i:03d}" for i in range(40)]
    return tt, {f"s{i}": tree_on(labels, rng, tt) for i in range(8)}


@pytest.fixture(scope="module")
def regimes(markers_differing, markers_common, synthetic):
    return {"markers_differing": markers_differing,
            "markers_common": markers_common,
            "synthetic": synthetic}


@pytest.fixture(params=REGIMES)
def regime(request, regimes):
    """One regime's ``(taxon_table, {name: tree})``, by name."""
    return regimes[request.param]


# ---- the distance matrix each property is read from ------------------------

_MATRIX_CACHE: dict = {}


def distance_matrix(trees, w):
    """``(names, D)`` over every pair whose distance is defined.

    The axioms below are properties of this matrix, so it is built once per
    regime and weight rather than once per test.  A name is dropped when any of
    its distances is undefined, which keeps ``D`` square and lets the embedding
    test read it without a second pass.
    """
    key = (id(trees), w)
    if key in _MATRIX_CACHE:
        return _MATRIX_CACHE[key]

    metric = BranchScoreMetric(w=w)
    names = [n for n in trees
             if all(_shared_parts(trees[n], trees[m]) is not None
                    for m in trees if m != n)]
    size = len(names)
    D = np.zeros((size, size))
    for i, a in enumerate(names):
        for j in range(i + 1, size):
            value = float(metric(trees[a], trees[names[j]])[0])
            D[i, j] = D[j, i] = value
    for i, a in enumerate(names):
        D[i, i] = float(metric(trees[a], trees[a])[0])
    _MATRIX_CACHE[key] = (names, D)
    return names, D


@pytest.fixture(params=WEIGHTS)
def matrix(request, regime):
    """``(names, D)`` for one regime at one weight."""
    _tt, trees = regime
    names, D = distance_matrix(trees, request.param)
    if len(names) < 3:
        pytest.skip("fewer than three trees have every distance defined")
    return names, D, request.param


# ---- 1. the distance is a metric -------------------------------------------

class TestTheDistanceIsAMetric:
    """What licenses treating these numbers as distances at all.

    Read from the matrix, so each property is asked of every defined pair of
    every regime at every weight rather than of a chosen pair.
    """

    def test_it_is_never_negative_and_never_above_one(self, matrix):
        """Both terms are ratios over the same splits, so each lies in [0, 1].

        The chart's cell size is fixed in these units, so a distance outside
        them would put trees in niches the grid does not allocate.
        """
        _names, D, _w = matrix
        assert D.min() >= 0.0
        assert D.max() <= 1.0

    def test_a_tree_is_at_no_distance_from_itself(self, matrix):
        """Exactly zero, not nearly zero.

        An anchor sits at barycentric 0 or 1 by construction, which is exactly
        on a niche boundary, so a residual of one float32 quantum moves it into
        the neighboring cell.
        """
        _names, D, _w = matrix
        assert np.array_equal(np.diag(D), np.zeros(D.shape[0]))

    def test_it_reads_the_same_either_way_round(self, matrix):
        """Bit for bit, not to a tolerance.

        The chart would otherwise depend on which argument the caller passed
        first, and the anchor matrix would not be the matrix it is embedded as.
        """
        _names, D, _w = matrix
        assert np.array_equal(D, D.T)

    def test_two_sides_of_a_triangle_are_at_least_the_third(self, matrix):
        """Anchor geometry has no consistent solution without this.

        Three anchors are placed by their three mutual distances, and a triple
        that violates the inequality cannot be drawn in any space.
        """
        names, D, _w = matrix
        for i, j, k in itertools.permutations(range(len(names)), 3):
            assert D[i, j] + D[j, k] >= D[i, k] - 1e-12, (
                names[i], names[j], names[k])


@pytest.mark.parametrize("w", [0.0, 0.5])
def test_a_tree_is_at_no_distance_from_itself_however_many_splits(w):
    """The self-distance holds as the split count grows.

    ``d^2`` is computed in the expanded form ``A - 2B + C``, which builds a
    result that should be zero as the difference of three terms near ``A``.
    Few splits cancel exactly, but past roughly 60 the residual survives and
    read about 2.4e-07, a float32 quantum rather than a distance.  Anchors sit
    at their own chart vertices, so that was the reading a gene surveyed on a
    chart it anchors received.

    The expanded form buys the device an O(1) update per move and is kept.  A
    squared score below ``_BRANCH_SCORE_SNAP`` of ``A + C`` is rounding and
    reads as zero.
    """
    rng = np.random.default_rng(64)
    tt = TaxonTable()
    newick = "(T0:%.6f,T1:%.6f)" % (rng.uniform(0.05, 2), rng.uniform(0.05, 2))
    for i in range(2, 64):
        newick = "(%s:%.6f,T%d:%.6f)" % (
            newick, rng.uniform(0.05, 2), i, rng.uniform(0.05, 2))
    tree = read_tree(newick + ";", tt, from_string=True)
    assert BranchScoreMetric(w=w)(tree, tree)[0] == 0.0


# ---- 2. a real configuration exists ----------------------------------------

class TestTheDistancesEmbedInAEuclideanSpace:
    """Gower's condition, which is what licenses the chart rather than the
    distance.

    A real configuration reproducing the distances exists exactly when the
    double-centered matrix is positive semi-definite.  Both terms of this
    metric are squared Euclidean distances, so a non-negative combination of
    them is too, and the condition holds by construction.  Measuring zero
    confirms that; it is not a finding about the data and must not be reported
    as one.
    """

    def test_the_double_centered_matrix_carries_no_negative_mass(self, matrix):
        names, D, _w = matrix
        if len(names) < 4:
            pytest.skip("no complete distance matrix over four or more trees")
        size = len(names)
        centering = np.eye(size) - np.ones((size, size)) / size
        gram = -0.5 * centering @ (D ** 2) @ centering
        eigenvalues = np.linalg.eigvalsh(gram)
        negative = -eigenvalues[eigenvalues < 0].sum()
        positive = eigenvalues[eigenvalues > 0].sum()
        assert negative <= 1e-9 * max(positive, 1e-30), (
            f"negative mass {negative:.3e} against positive {positive:.3e}")


# ---- 3. the distance reads dissimilarity, not the size of the comparison ----

class TestTheDistanceDoesNotTrackTheTaxonCount:

    def test_it_holds_as_the_shared_taxa_grow(self):
        """The same two trees, cut to nested subsets, read one distance.

        The branch score alone grows about 15-fold over this range, because it
        sums over 2m-3 splits.  The ratio form cancels that.
        """
        rng = np.random.default_rng(5)
        tt = TaxonTable()
        labels = [f"t{i:04d}" for i in range(400)]
        a, b = tree_on(labels, rng, tt), tree_on(labels, rng, tt)
        metric = BranchScoreMetric(w=0.5)
        got = [metric(a.restrict(labels[:n]), b.restrict(labels[:n]))[0]
               for n in (50, 100, 200, 400)]
        assert max(got) / min(got) < 1.25, f"distance drifted with size: {got}"

    def test_it_ignores_a_rescaling_of_every_branch(self):
        """Tripling every branch of one tree is not a change in shape.

        The branch term compares the two split-length vectors after each is
        scaled to unit length, so a common factor divides out.
        """
        rng = np.random.default_rng(11)
        tt = TaxonTable()
        labels = [f"t{i:03d}" for i in range(60)]
        a, b = tree_on(labels, rng, tt), tree_on(labels, rng, tt)
        scaled = read_tree(b.as_newick(), TaxonTable(), from_string=True)
        scaled.edge_len = scaled.edge_len * 3.0
        scaled.global_leaf_indices = b.global_leaf_indices
        metric = BranchScoreMetric(w=0.0)          # branch term only
        assert metric(a, b)[0] == pytest.approx(metric(a, scaled)[0], rel=1e-6)


# ---- 4. the distance is of the tree, not of its representation -------------

class TestTheDistanceDoesNotSeeTheRepresentation:

    def test_rerooting_neither_tree_moves_it(self, markers_differing):
        """A split is a property of the unrooted tree, and so is the distance."""
        from test_metric_representation_invariance import _reroot_variants
        tt, trees = markers_differing
        metric = BranchScoreMetric()
        a, b = MARKERS[0], MARKERS[1]
        want = float(metric(trees[a], trees[b])[0])
        for nwk in _reroot_variants(trees[a], tt)[:4]:
            variant = read_tree(nwk, tt, from_string=True)
            got = float(metric(variant, trees[b])[0])
            assert got == pytest.approx(want, rel=1e-9, abs=1e-12), nwk

    def test_scaling_every_branch_leaves_the_topology_term(self,
                                                           markers_differing):
        """At full topology weight the branch lengths cannot matter."""
        _tt, trees = markers_differing
        metric = BranchScoreMetric(w=1.0)
        a, b = MARKERS[0], MARKERS[1]
        want = float(metric(trees[a], trees[b])[0])
        scaled = copy.deepcopy(trees[a])
        scaled.edge_len = scaled.edge_len * 3.7
        assert float(metric(scaled, trees[b])[0]) == pytest.approx(want,
                                                                   rel=1e-12)


# ---- 5. restriction is what it claims --------------------------------------

class TestRestrictionIsWhatItClaims:

    def test_the_pair_reads_the_same_as_the_restricted_pair(self,
                                                            markers_differing):
        """The comparison on shared taxa equals building both subtrees first.

        This is the definition the device sweep is checked against in
        ``test_masked_sweep``, so it has to be pinned on the host too.
        """
        _tt, trees = markers_differing
        checked = 0
        for a, b in itertools.combinations(trees, 2):
            parts = _shared_parts(trees[a], trees[b])
            if parts is None:
                continue
            shared = sorted(set(trees[a].leaf_labels)
                            & set(trees[b].leaf_labels))
            # Both are cut by hand here, so the first is handed its own map and
            # the second needs no further cut, with nothing remembered between
            # pairs.
            direct = _parts_of(trees[a].restrict(shared).split_arrays(),
                               trees[b].restrict(shared), len(shared),
                               None, None)
            assert parts == pytest.approx(direct, rel=1e-12, abs=1e-15), (a, b)
            checked += 1
        assert checked > 0

    def test_an_identical_taxon_set_is_not_restricted_at_all(self,
                                                             markers_common):
        """No restriction means the reading is exact rather than estimated."""
        _tt, trees = markers_common
        for a, b in itertools.combinations(trees, 2):
            parts = _shared_parts(trees[a], trees[b])
            assert parts is not None
            assert parts[4] == trees[a].n_leaves

    def test_one_tree_cut_two_ways_agrees_with_itself(self):
        """Two subsets of one tree hold the same shape on the taxa they share.

        Nothing about the two subtrees is equal as written; only the topology
        they induce on the intersection is, which is what the distance reads.
        """
        rng = np.random.default_rng(7)
        tt = TaxonTable()
        labels = [f"t{i:03d}" for i in range(80)]
        base = tree_on(labels, rng, tt)
        first = base.restrict([x for x in labels if x not in set(labels[0::10])])
        second = base.restrict([x for x in labels if x not in set(labels[5::10])])
        distance, quality = BranchScoreMetric(w=0.5)(first, second)
        assert distance == pytest.approx(0.0, abs=1e-9)
        assert quality > 0.99


# ---- 6. the Robinson-Foulds term -------------------------------------------

class TestTheRobinsonFouldsTerm:

    def test_it_is_even(self, markers_differing):
        """Two binary trees on one taxon set hold the same number of splits.

        The count is ``|S1| + |S2| - 2 * shared`` with the two counts equal, so
        an odd value means one tree lost a split, which is what a key collision
        does.
        """
        _tt, trees = markers_differing
        for a, b in itertools.combinations(trees, 2):
            parts = _shared_parts(trees[a], trees[b])
            if parts is None:
                continue
            assert parts[3] % 2 == 0, (a, b, parts[3])

    def test_it_stays_within_its_maximum(self, markers_differing):
        """The terminal splits always agree, so RF cannot reach 2 (2m - 3)."""
        _tt, trees = markers_differing
        for a, b in itertools.combinations(trees, 2):
            parts = _shared_parts(trees[a], trees[b])
            if parts is None:
                continue
            rf, n_shared = parts[3], parts[4]
            assert 0.0 <= rf <= 2.0 * n_shared - 6.0, (a, b, rf, n_shared)

    def test_a_tree_against_itself_shares_every_split(self, markers_differing):
        _tt, trees = markers_differing
        for name, tree in trees.items():
            assert _shared_parts(tree, tree)[3] == 0.0, name

    def test_a_restricted_tree_holds_the_splits_a_binary_tree_holds(
            self, markers_differing):
        """Restricting a binary tree gives a binary tree, so 2m-3 splits.

        The Robinson-Foulds maximum is derived from that count, so a restricted
        tree holding fewer would put the topology term over one.
        """
        _tt, trees = markers_differing
        for a, b in itertools.combinations(trees, 2):
            shared = sorted(set(trees[a].leaf_labels)
                            & set(trees[b].leaf_labels))
            if len(shared) < METRIC_MIN_SHARED_TAXA:
                continue
            for name in (a, b):
                restricted = trees[name].restrict(shared)
                assert len(restricted.split_lengths()) == 2 * len(shared) - 3
