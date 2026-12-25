"""Neighbor joining runs at the taxon counts a real data set reaches.

The algorithm costs O(n^3), which sets the shape of the curve. The constant in
front of it must stay small enough that a marker gene over a few thousand
genomes builds in a reasonable time.

The golden strings below come from the implementation these tests were written
against. They hold the tie break and every branch length, so a change that
makes the search faster but moves a tree fails here.
"""
import time

import numpy as np
import pytest

from hifuku.nj import _neighbor_join

# Integer distances make exact ties in Q, so this case drives the tie break.
TIE_HEAVY_D = [
    [0, 1, 3, 2, 2, 2, 3, 1, 2], [1, 0, 3, 2, 1, 2, 1, 3, 3],
    [3, 3, 0, 2, 1, 2, 2, 2, 3], [2, 2, 2, 0, 3, 1, 3, 2, 2],
    [2, 1, 1, 3, 0, 3, 1, 1, 1], [2, 2, 2, 1, 3, 0, 2, 3, 1],
    [3, 1, 2, 3, 1, 2, 0, 2, 3], [1, 3, 2, 2, 1, 3, 2, 0, 1],
    [2, 3, 3, 2, 1, 1, 3, 1, 0],
]
#: The tree the join returns on that matrix, to the last digit.
#:
#: Two of these branch lengths moved by one unit in the last place when the row
#: sums stopped being rebuilt from the matrix on every step and started being
#: carried and corrected, which sums the same values in a different order.  The
#: topology and every tie break are unchanged, and the largest difference over
#: the whole tree was 1.1e-16.  The string is pinned because a change to it
#: should be noticed and explained, not because the last digit means anything.
TIE_HEAVY_NEWICK = (
    "(((s0:0.625,s7:0.375):0.28125,((s1:0.4285714285714286,"
    "s6:0.5714285714285714):0.53125,(s2:0.95,s4:0.050000000000000044)"
    ":0.21875):0.46875):0.171875,((s3:0.5416666666666666,"
    "s5:0.45833333333333337):0.4791666666666667,s8:0.5208333333333333)"
    ":0.171875);"
)


def euclidean_distances(n, dim, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((n, dim))
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, 0.0)
    return D


class TestOutputIsUnchanged:
    """The faster search returns the tree the old search returned."""

    def test_tie_break_result_is_unchanged(self):
        D = np.array(TIE_HEAVY_D, dtype=float)
        labels = [f"s{i}" for i in range(len(TIE_HEAVY_D))]
        assert _neighbor_join(labels, D) == TIE_HEAVY_NEWICK

    def test_result_does_not_depend_on_input_order(self):
        D = euclidean_distances(14, 5, seed=4)
        labels = [f"t{i:02d}" for i in range(14)]
        first = _neighbor_join(labels, D)
        order = np.random.default_rng(2).permutation(14)
        shuffled = _neighbor_join([labels[i] for i in order],
                                  D[np.ix_(order, order)])
        assert first == shuffled

    def test_repeated_calls_agree(self):
        D = euclidean_distances(20, 4, seed=9)
        labels = [f"t{i:02d}" for i in range(20)]
        assert _neighbor_join(labels, D) == _neighbor_join(labels, D)


class TestSearchCost:

    @pytest.mark.bench
    def test_eight_hundred_taxa_join_quickly(self):
        """800 taxa take about 26 s when the search sorts every pair.

        Ranking every pair by key on every step costs more than the join
        itself. Finding the least Q and ranking only the pairs that tie with it
        gives the same tree. The bound of 6 s reports the sort if it returns.

        The search runs on Numba's worker threads, so this thread's processor
        time would not see it, and the process's processor time includes the
        workers' wait between parallel regions, about 1 s for an 80 ms join.
        The test therefore reads elapsed time, and keeps the shortest of three
        joins: a preemption of the host only adds time, and must strike every
        join to raise the shortest.
        """
        D = euclidean_distances(800, 12, seed=0)
        labels = [f"t{i:05d}" for i in range(800)]
        elapsed = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            _neighbor_join(labels, D)
            elapsed = min(elapsed, time.perf_counter() - start)
        assert elapsed < 6.0, f"800 taxa took {elapsed:.1f}s"
