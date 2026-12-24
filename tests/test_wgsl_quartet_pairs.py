"""Tests for the quartet pair distances on a WebGPU device.

``hifuku.wgsl.pairs`` computes the squared quartet distance of each pair of a
set of trees on one sample: the device sums the shape term in float32, and the
host adds the rate term in float64.  The oracle is the numba pair function,
:meth:`hifuku.metric.QuartetMetric.pair_distance_function`.  A device value
and the square of the numba value agree within the sum of the float32 bound,
at the depth of the device reduction, and the float64 bound
(:func:`hifuku.precision.quartet_squared_distance_error`).

The trees are the neighbor-joining tree of one gene of the NCLDV markers,
copies of it with changed branch lengths, one exact copy, and random trees on
its taxa.  So the distances go from zero to those of unrelated trees.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices
from hifuku.metric import QuartetMetric, QuartetSample
from hifuku.metric.quartet_reference import rate_term
from hifuku.nj import nj_tree
from hifuku.synthetic_trees import ordered_random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

from tests.fixture_inputs import NCLDV_MARKERS
from tests.wgsl_support import needs_device

pytestmark = [needs_device,
              pytest.mark.skipif(not (NCLDV_MARKERS / "primase.faa").exists(),
                                 reason="NCLDV marker fixtures absent")]

#: The gene whose taxa the trees hold.
GENE = "primase"
#: The sample sizes of the tests: a power of two and a size that is not one.
SAMPLE_SIZES = (512, 777)


@pytest.fixture(scope="module")
def trees():
    """Fourteen trees on the taxa of GENE.

    The NJ tree, nine copies with each length scaled by a random factor in
    [0.5, 2], one exact copy of the NJ tree, and three random trees.
    """
    tt = TaxonTable()
    with warnings.catch_warnings():
        # The NJ tree's warnings about saturated pairs do not concern a test
        # of the distances among trees.
        warnings.simplefilter("ignore")
        gene = nj_tree(load_alignment(str(NCLDV_MARKERS / f"{GENE}.faa"), tt), tt)
    rng = np.random.default_rng(3)
    out = [gene]
    for _ in range(9):
        copy = read_tree(gene.as_newick(), tt, from_string=True)
        copy.edge_len[:] = copy.edge_len * rng.uniform(0.5, 2.0, copy.edge_len.shape)
        out.append(copy)
    out.append(read_tree(gene.as_newick(), tt, from_string=True))
    labels = list(gene.leaf_labels)
    out += [read_tree(ordered_random_newick(labels, rng), tt, from_string=True)
            for _ in range(3)]
    for t in out:
        _set_global_leaf_indices(t, tt)
    return out


def metric_on(trees, n, rho=0.0):
    """The metric of the trees, with rho, on a sample of ``n`` quartets of
    the taxa of the first tree."""
    first = trees[0]
    sample = QuartetSample(first.global_leaf_indices[:first.n_leaves], n=n)
    return QuartetMetric.from_anchors(trees[:1], rho=rho).with_sample(sample)


def numba_squared(metric, trees):
    """The squared numba distances, in the condensed upper-triangle order."""
    i, j = np.triu_indices(len(trees), 1)
    return metric.pair_distance_function(trees)(np.column_stack([i, j])) ** 2


def assert_within_bound(metric, trees, got):
    """Each device value is within the bound of the numba value."""
    from hifuku.wgsl.pairs import pair_squared_bounds
    want = numba_squared(metric, trees)
    assert got.shape == want.shape and got.dtype == np.float64
    bound = pair_squared_bounds(metric, trees, want)
    assert bound.shape == want.shape and (bound > 0).all()
    for p in range(len(want)):
        assert abs(got[p] - want[p]) <= bound[p], (p, got[p], want[p], bound[p])


@pytest.mark.parametrize("n", SAMPLE_SIZES)
def test_the_device_pairs_match_numba(trees, n):
    from hifuku.wgsl.pairs import pair_squared_distances
    metric = metric_on(trees, n)
    got = pair_squared_distances(metric, trees)
    assert_within_bound(metric, trees, got)
    # The exact copy of the NJ tree, tree 10, is at distance zero from it.
    # The pair (0, j) is entry j - 1 of the condensed order.
    assert got[10 - 1] == 0.0


@pytest.mark.parametrize("n", SAMPLE_SIZES)
def test_the_device_pairs_cross_blocks_of_four(trees, n):
    """A binding cap of four trees' columns gives blocks of four, so the
    pairs lie within one block and across two blocks."""
    from hifuku.wgsl.device import limited
    from hifuku.wgsl.pairs import block_size, pair_squared_distances
    metric = metric_on(trees, n)
    with limited(storage=4 * 8 * n):
        assert block_size(n) == 4
        got = pair_squared_distances(metric, trees)
    assert_within_bound(metric, trees, got)
    # The blocks change only which pairs share a dispatch, not a sum.
    assert np.array_equal(got, pair_squared_distances(metric, trees))


def test_the_submits_of_one_block_give_the_same_values(trees, monkeypatch):
    """One block holds every tree, and a cap of five pairs per submit splits
    its pairs into several submits.  The values are those of one submit,
    bit for bit."""
    import hifuku.wgsl.pairs as pairs
    from hifuku.wgsl.device import profiling
    metric = metric_on(trees, SAMPLE_SIZES[1])
    assert pairs.block_size(SAMPLE_SIZES[1]) >= len(trees)
    whole = pairs.pair_squared_distances(metric, trees)
    monkeypatch.setattr(pairs, "QUARTET_PAIR_SUBMIT", 5)
    with profiling() as records:
        chunked = pairs.pair_squared_distances(metric, trees)
    assert len(records) == -(-len(whole) // 5)
    assert np.array_equal(chunked, whole)


def test_fewer_than_two_trees_give_no_pairs_and_no_dispatch(trees):
    from hifuku.wgsl.device import profiling
    from hifuku.wgsl.pairs import pair_squared_distances
    metric = metric_on(trees, SAMPLE_SIZES[0])
    with profiling() as records:
        for some in ([], trees[:1]):
            got = pair_squared_distances(metric, some)
            assert got.shape == (0,) and got.dtype == np.float64
    assert records == []


def test_progress_follows_each_submit_and_stop_ends_the_loop(trees):
    from hifuku.wgsl.device import limited
    from hifuku.wgsl.pairs import PairsStopped, pair_squared_distances
    n = SAMPLE_SIZES[0]
    metric = metric_on(trees, n)
    total = len(trees) * (len(trees) - 1) // 2
    seen = []
    with limited(storage=4 * 8 * n):
        pair_squared_distances(metric, trees, progress=lambda d, t: seen.append((d, t)))
    assert len(seen) > 1
    assert [t for _d, t in seen] == [total] * len(seen)
    assert seen[-1][0] == total and all(a[0] < b[0] for a, b in zip(seen, seen[1:]))
    calls = []
    with limited(storage=4 * 8 * n), pytest.raises(PairsStopped):
        pair_squared_distances(metric, trees, progress=lambda d, t: calls.append(d),
                               stop=lambda: True)
    assert len(calls) == 1


def test_the_rate_term_comes_from_the_host(trees):
    """At rho > 0 each value is (1 - rho) times the device shape term plus
    rho times H^2 of the host's float64 s, and it matches numba."""
    from hifuku.wgsl.pairs import pair_columns, pair_squared_distances
    n, rho = SAMPLE_SIZES[1], 0.3
    shape = pair_squared_distances(metric_on(trees, n), trees)
    metric = metric_on(trees, n, rho)
    got = pair_squared_distances(metric, trees)
    _top, _central, s = pair_columns(metric, trees, metric.sample)
    i, j = np.triu_indices(len(trees), 1)
    rate = np.array([rate_term(s[a], s[b]) for a, b in zip(i, j)])
    assert np.array_equal(got, (1.0 - rho) * shape + rho * rate)
    assert_within_bound(metric, trees, got)


def test_a_size_beyond_the_float32_bound_condition_raises(trees, monkeypatch):
    """The bound needs path_edges + N + 1 <= the limit.  At the limit the
    function runs, and one below the sum it raises."""
    import hifuku.wgsl.pairs as pairs
    n = SAMPLE_SIZES[0]
    metric = metric_on(trees, n)
    edges = max(t.n_nodes for t in trees) - 1
    monkeypatch.setattr(pairs, "QUARTET_PAIR_SIZE_LIMIT", edges + n + 1)
    pairs.pair_squared_distances(metric, trees)
    monkeypatch.setattr(pairs, "QUARTET_PAIR_SIZE_LIMIT", edges + n)
    with pytest.raises(ValueError, match="2\\^28|size"):
        pairs.pair_squared_distances(metric, trees)


def test_the_host_columns_are_those_of_the_metric(trees):
    from hifuku.metric.quartet import quartet_columns
    from hifuku.wgsl.pairs import pair_columns
    metric = metric_on(trees, SAMPLE_SIZES[0])
    top, central, s = pair_columns(metric, trees, metric.sample)
    assert top.dtype == np.int32 and central.dtype == np.float32 and s.dtype == np.float64
    assert top.shape == central.shape == (len(trees), SAMPLE_SIZES[0])
    for row, tree in enumerate(trees):
        t, c, p = quartet_columns(tree, metric.sample.quartets)
        assert np.array_equal(top[row], t.astype(np.int32))
        assert np.array_equal(central[row], c.astype(np.float32))
        assert s[row] == metric._tree_terms(tree, metric.sample.quartets)[2]
