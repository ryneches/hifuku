"""Split coordinates are exact on the taxa every tree of a cloud holds.

On one taxon set the tree metric is squared Euclidean, so
``split_coordinates`` writes each tree as a point whose ordinary distance to
another point is the tree distance
(``docs/theory/algebra/kuhner1994-robinson1981-shared-taxa-metric.py``).

A split key covers the whole taxon set of the tree that holds it, so trees on
different taxon sets key the same bipartition differently and cannot be
compared split for split. Distances measured pair by pair on the taxa each pair
shares are not Euclidean
(``docs/theory/algebra/kuhner1994-robinson1981-leaf-set-restriction.py``).
``split_coordinates`` therefore reads every tree of a cloud on the taxa that
all of them hold. On those taxa the cloud is again one taxon set, and the
coordinates are exact. The taxa it leaves out are reported, and a cloud that
holds too few taxa in common is refused.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from hifuku.constants import METRIC_MIN_SHARED_TAXA
from hifuku.metric import BranchScoreMetric
from hifuku.ordination import split_coordinates
from hifuku.taxa import TaxonTable
from tests.test_undefined_distance_refused import _random_tree

#: More taxa than the metric needs to measure a pair, with room to drop some.
_N_WIDE = METRIC_MIN_SHARED_TAXA + 20
_N_NARROW = METRIC_MIN_SHARED_TAXA + 8


@pytest.fixture(scope="module")
def taxa():
    tt = TaxonTable()
    return tt, [f"t{i:03d}" for i in range(_N_WIDE)]


@pytest.fixture(scope="module")
def trees(taxa):
    """Two trees on one taxon set, a third on a subset of it, and a fourth on
    an overlapping set that the third does not contain."""
    tt, wide = taxa
    a, _ = _random_tree(wide, tt, 0)
    b, _ = _random_tree(wide, tt, 1)
    c, _ = _random_tree(wide[:_N_NARROW], tt, 2)
    d, _ = _random_tree(wide[4:], tt, 3)
    return a, b, c, d


@pytest.fixture(scope="module")
def metric():
    return BranchScoreMetric(w=0.5)


def _coordinate_distance(trees, metric):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = split_coordinates(trees, metric)
    return float(np.linalg.norm(X[0] - X[1]))


def test_coordinates_reproduce_the_metric_on_one_taxon_set(trees, metric):
    a, b, _c, _d = trees
    want = float(metric(a, b)[0])
    assert _coordinate_distance([a, b], metric) == pytest.approx(
        want, rel=1e-9, abs=1e-12)


def test_one_taxon_set_warns_nothing(trees, metric):
    a, b, _c, _d = trees
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        split_coordinates([a, b], metric)


def test_a_pair_on_two_taxon_sets_gets_the_metric_distance(trees, metric):
    """Two trees share exactly the taxa the metric reads them on."""
    a, _b, c, _d = trees
    want = float(metric(a, c)[0])
    assert _coordinate_distance([a, c], metric) == pytest.approx(
        want, rel=1e-9, abs=1e-12)


def test_the_order_of_the_trees_does_not_matter(trees, metric):
    a, _b, c, _d = trees
    assert _coordinate_distance([c, a], metric) == pytest.approx(
        _coordinate_distance([a, c], metric), rel=1e-12, abs=1e-15)


def test_a_cloud_is_read_on_the_taxa_all_its_trees_hold(trees, metric):
    """With three taxon sets, every pair is measured on the common taxa, which
    are fewer than some pairs share."""
    a, _b, c, d = trees
    common = sorted(set(a.leaf_labels) & set(c.leaf_labels)
                    & set(d.leaf_labels))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = split_coordinates([a, c, d], metric)
    cut = [t.restrict(common) for t in (a, c, d)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        want = float(metric(cut[i], cut[j])[0])
        assert float(np.linalg.norm(X[i] - X[j])) == pytest.approx(
            want, rel=1e-9, abs=1e-12), (i, j)


def test_the_taxa_left_out_are_reported(trees, metric):
    a, _b, c, _d = trees
    left_out = len(set(a.leaf_labels) - set(c.leaf_labels))
    with pytest.warns(UserWarning, match=f"leave out {left_out} taxa"):
        split_coordinates([a, c], metric)


def test_a_cloud_with_too_few_common_taxa_is_refused(taxa, metric):
    tt, wide = taxa
    few = METRIC_MIN_SHARED_TAXA - 1
    left, _ = _random_tree(wide[:few] + [f"x{i:03d}" for i in range(20)], tt, 4)
    right, _ = _random_tree(wide[:few] + [f"y{i:03d}" for i in range(20)], tt, 5)
    with pytest.raises(ValueError, match=f"hold {few} taxa in common"):
        split_coordinates([left, right], metric)
