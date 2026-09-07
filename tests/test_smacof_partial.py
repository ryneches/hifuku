"""The weighted embedding reads only the pairs it is given a weight for.

A marker gene is absent from some genomes, so two gene trees may share too few
taxa for a distance between them to be defined. Such a pair carries a weight of
zero and its entry in the matrix holds nothing.

The embedding must then place those two trees from the pairs that are defined:
markers A and B may share no taxon while both share taxa with C. Reading the
entry that was supposed to be missing would make that inference look like it
worked when it had been handed the answer.
"""
from __future__ import annotations

import numpy as np
import pytest

from hifuku.charts import smacof


def configuration(n, dim=2, seed=0):
    """A known Euclidean configuration and its full distance matrix."""
    points = np.random.default_rng(seed).normal(size=(n, dim))
    D = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    return points, D


def hold_out(D, pairs):
    """Weights that drop *pairs*, and a matrix holding nothing for them."""
    n = D.shape[0]
    W = np.ones((n, n))
    np.fill_diagonal(W, 0.0)
    given = D.copy()
    for i, j in pairs:
        W[i, j] = W[j, i] = 0.0
        given[i, j] = given[j, i] = 0.0     # the entry carries no value
    return W, given


class TestUnweightedEntriesAreNotRead:

    def test_a_held_out_distance_is_recovered_from_the_others(self):
        """Markers A and B share no taxon, and both share taxa with the rest."""
        _points, D = configuration(9, seed=1)
        W, given = hold_out(D, [(0, 1)])
        X = smacof(given, W, dim=2, seed=0)
        got = np.linalg.norm(X[0] - X[1])
        assert got == pytest.approx(D[0, 1], rel=0.05)

    def test_the_answer_does_not_change_when_the_dropped_entry_changes(self):
        """The clearest statement of the property: that cell is not read."""
        _points, D = configuration(9, seed=1)
        W, given = hold_out(D, [(0, 1)])
        poisoned = given.copy()
        poisoned[0, 1] = poisoned[1, 0] = 47.0      # a value nothing should use
        first = smacof(given, W, dim=2, seed=0)
        second = smacof(poisoned, W, dim=2, seed=0)
        assert np.allclose(first, second, atol=1e-9)

    def test_several_held_out_pairs_are_recovered(self):
        _points, D = configuration(12, seed=3)
        pairs = [(0, 1), (2, 5), (3, 7), (4, 9)]
        W, given = hold_out(D, pairs)
        X = smacof(given, W, dim=2, seed=0)
        for i, j in pairs:
            got = np.linalg.norm(X[i] - X[j])
            assert got == pytest.approx(D[i, j], rel=0.10), (i, j)

    def test_the_pairs_that_were_given_are_still_reproduced(self):
        _points, D = configuration(10, seed=5)
        W, given = hold_out(D, [(0, 1), (2, 3)])
        X = smacof(given, W, dim=2, seed=0)
        err = [abs(np.linalg.norm(X[i] - X[j]) - D[i, j])
               for i in range(10) for j in range(i + 1, 10) if W[i, j] > 0]
        assert max(err) < 0.05


class TestTwoGroupsThatNoPairJoins:
    """Chart selection grows a set one chart at a time, so a partly covered
    graph is an ordinary state rather than an error. The groups must still
    embed, and each must hold its own shape."""

    def _split(self):
        _points, D = configuration(8, seed=2)
        W = np.zeros((8, 8))
        for i in range(4):
            for j in range(4):
                if i != j:
                    W[i, j] = W[i + 4, j + 4] = 1.0
        return D, W

    def test_a_configuration_is_still_returned(self):
        D, W = self._split()
        X = smacof(D, W, dim=2, seed=0)
        assert X.shape == (8, 2)
        assert np.all(np.isfinite(X))

    def test_each_group_still_reproduces_its_own_distances(self):
        D, W = self._split()
        X = smacof(D, W, dim=2, seed=0)
        err = [abs(np.linalg.norm(X[i] - X[j]) - D[i, j])
               for i in range(8) for j in range(i + 1, 8) if W[i, j] > 0]
        assert max(err) < 0.05

    def test_the_groups_do_not_sit_on_top_of_one_another(self):
        D, W = self._split()
        X = smacof(D, W, dim=2, seed=0)
        across = min(np.linalg.norm(X[i] - X[j])
                     for i in range(4) for j in range(4, 8))
        assert across > 0.0


class TestTheFullyWeightedCaseIsUnchanged:

    def test_every_pair_weighted_reproduces_the_distances(self):
        _points, D = configuration(10, seed=7)
        W = np.ones((10, 10))
        np.fill_diagonal(W, 0.0)
        X = smacof(D, W, dim=2, seed=0)
        err = [abs(np.linalg.norm(X[i] - X[j]) - D[i, j])
               for i in range(10) for j in range(i + 1, 10)]
        assert max(err) < 1e-6
