"""Tests of the parallel numba kernels of the quartet Jensen-Shannon distance.

The pure Python reference (``hifuku.metric.quartet_reference``) is the oracle.
Each test compares the numba result with the reference result on the same
trees and the same sample:

- The topology codes must be equal.
- A central or pendant length must agree within the bound of recursive
  summation on each side (higham2002accuracy, Eq. 4.4), because the two
  implementations add the same edges in different orders.
- A distance must agree within the sum of the float64 bounds of
  ``hifuku.precision.quartet_distance_error`` at the two computed values,
  because each value is within its bound of the exact distance.

No tolerance in this file comes from an observed difference.

The quality baseline is checked against the plug-in form of docs/theory/
algebra/endres2003metric-lin1991divergence-quartet-quality-baseline.py,
evaluated with the reference distributions and divergence over every pair of
the sample.

Ref: higham2002accuracy (Lemma 3.1, gamma_n; Eq. 4.4, recursive summation).
Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence in bits).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from hifuku.constants import QUARTET_N, QUARTET_QUALITY_DELTA, QUARTET_RHO, QUARTET_SALT
from hifuku.metric import QuartetMetric, QuartetSample, TreeMetric
from hifuku.metric import quartet as qm
from hifuku.metric import quartet_reference as qr
from hifuku.precision import (ARITHMETIC_ERROR, FLOAT64_UNIT_ROUNDOFF, gamma_bound,
                              quartet_distance_error, quartet_squared_distance_error)
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

U64 = FLOAT64_UNIT_ROUNDOFF
#: The relative error of exp, log and log1p in float64 (an assumption from
#: the maximum known errors of the GNU C Library; see ARITHMETIC_ERROR).
U_F = ARITHMETIC_ERROR["float64"]["log"][1]

#: An arbitrary scale constant.  Every property below holds for any k > 0.
K = 10.0


def gamma(k: int) -> float:
    """``gamma_k`` in float64 (:func:`hifuku.precision.gamma_bound`)."""
    return gamma_bound(k, U64)


# -- trees ------------------------------------------------------------------

def random_topology(n, rng):
    nodes = [f"t{i}" for i in range(n)]
    while len(nodes) > 2:
        i, j = sorted(rng.choice(len(nodes), size=2, replace=False))
        b = nodes.pop(j)
        a = nodes.pop(i)
        nodes.append((a, b))
    return (nodes[0], nodes[1])


def newick(t, length_of):
    def walk(x):
        if isinstance(x, tuple):
            return f"({walk(x[0])},{walk(x[1])}):{length_of(False)!r}"
        return f"{x}:{length_of(True)!r}"
    left, right = t
    return f"({walk(left)},{walk(right)});"


def make_tree(n_taxa, rng, table, zero_fraction=0.1, internal_factor=1.0):
    """A random tree with exponential edge lengths.

    A share ``zero_fraction`` of the edges has length zero.  Each internal
    edge is multiplied by ``internal_factor``: a small factor gives a
    near-star tree and a large factor gives large scaled lengths.
    """
    def length_of(is_leaf):
        if rng.random() < zero_fraction:
            return 0.0
        v = float(rng.exponential(0.1))
        return v if is_leaf else v * internal_factor
    return read_tree(newick(random_topology(n_taxa, rng), length_of), table,
                     from_string=True)


def scaled(tree, factor):
    out = copy.deepcopy(tree)
    out.edge_len = tree.edge_len * factor
    return out


def global_taxa(tree):
    return sorted(int(v) for v in tree.global_leaf_indices[:tree.n_leaves])


def reference_columns(tree, quartets):
    rows = [qr.column(tree, row) for row in quartets]
    return ([r[0] for r in rows], np.array([r[1] for r in rows]),
            np.array([r[2] for r in rows]))


def column_bound(tree) -> float:
    """The relative bound between two computed sums of the same edges.

    Each implementation adds at most ``n_nodes - 1`` non-negative lengths, so
    each sum is within gamma_(n_nodes - 2) of the exact sum S.  Two sums a and
    b then differ by at most 2 gamma S, and S <= max(a, b) / (1 - gamma).
    """
    g = gamma(tree.n_nodes - 2)
    return 2.0 * g / (1.0 - g)


def assert_columns_match(tree, quartets):
    topology, central, pendant = qm.quartet_columns(tree, quartets)
    r_topology, r_central, r_pendant = reference_columns(tree, quartets)
    assert topology.dtype == np.int8
    assert central.dtype == np.float64 and pendant.dtype == np.float64
    assert topology.tolist() == r_topology
    bound = column_bound(tree)
    assert np.all(np.abs(central - r_central)
                  <= bound * np.maximum(central, r_central))
    assert np.all(np.abs(pendant - r_pendant)
                  <= bound * np.maximum(pendant, r_pendant))
    assert np.all((central == 0.0) == (topology == -1))


def distance_bound(d_a, d_b, n, path_edges, rho):
    """Each computed distance is within its float64 bound of the exact one."""
    return (quartet_distance_error(n, "float64", d_a, path_edges, rho)
            + quartet_distance_error(n, "float64", d_b, path_edges, rho))


# -- columns ------------------------------------------------------------------

#: (taxa, sample size, share of zero edges, internal factor).  The sample is
#: smaller on the large trees, because the reference reads each column in
#: plain Python.
COLUMN_CASES = [
    (5, 100, 0.0, 1.0),
    (6, 100, 0.3, 1.0),
    (17, 1000, 0.1, 1.0),
    (64, 1000, 0.2, 1.0),
    (64, 500, 0.1, 1e-9),
    (64, 500, 0.1, 1e3),
    (200, 300, 0.1, 1.0),
    (512, 200, 0.1, 1.0),
]


@pytest.mark.parametrize("n_taxa,n,zero_fraction,factor", COLUMN_CASES)
def test_columns_match_the_reference(n_taxa, n, zero_fraction, factor):
    rng = np.random.default_rng(n_taxa + n)
    tree = make_tree(n_taxa, rng, TaxonTable(), zero_fraction, factor)
    quartets = qr.sample(global_taxa(tree), n, QUARTET_SALT)
    assert_columns_match(tree, quartets)


def test_columns_of_a_caterpillar():
    """A caterpillar has the deepest leaves, so each climb is longest."""
    rng = np.random.default_rng(2)
    t = "t0"
    for i in range(1, 199):
        t = (t, f"t{i}")
    text = newick((t, "t199"), lambda leaf: 0.0 if rng.random() < 0.1
                  else float(rng.exponential(0.1)))
    tree = read_tree(text, TaxonTable(), from_string=True)
    quartets = qr.sample(global_taxa(tree), 300, QUARTET_SALT)
    assert_columns_match(tree, quartets)


def test_columns_of_a_tree_with_every_internal_edge_zero():
    rng = np.random.default_rng(3)
    tree = make_tree(30, rng, TaxonTable(), 0.0, 0.0)
    quartets = qr.sample(global_taxa(tree), 500, QUARTET_SALT)
    topology, central, _ = qm.quartet_columns(tree, quartets)
    assert np.all(topology == -1) and np.all(central == 0.0)
    assert_columns_match(tree, quartets)


def test_columns_refuse_a_bad_quartet():
    rng = np.random.default_rng(4)
    tree = make_tree(10, rng, TaxonTable())
    q = np.array([global_taxa(tree)[:4]], dtype=np.int64)
    with pytest.raises(ValueError):
        qm.quartet_columns(tree, q[:, [1, 0, 2, 3]])
    with pytest.raises(ValueError):
        qm.quartet_columns(tree, np.array([[q[0, 0], q[0, 1], q[0, 2], 999]]))
    with pytest.raises(ValueError):
        qm.quartet_columns(tree, q[:, :3])


def test_columns_of_an_empty_sample():
    rng = np.random.default_rng(5)
    tree = make_tree(10, rng, TaxonTable())
    topology, central, pendant = qm.quartet_columns(
        tree, np.empty((0, 4), dtype=np.int64))
    assert topology.shape == central.shape == pendant.shape == (0,)


# -- distributions ------------------------------------------------------------

def test_tree_distributions_match_the_reference():
    rng = np.random.default_rng(6)
    tree = make_tree(40, rng, TaxonTable(), 0.2)
    quartets = qr.sample(global_taxa(tree), 1000, QUARTET_SALT)
    topology, central, pendant = qm.quartet_columns(tree, quartets)
    got = qm.tree_distributions(topology, central, pendant, K)
    x = qr.scaled_lengths(central, pendant, K)
    want = np.array([qr.distribution(int(t), v) for t, v in zip(topology, x)])
    # The same operations on the same inputs: the scale, exp, a division by
    # 3 and 1 - 2 v.  Only the order of the sum for s differs, by at most
    # gamma_(N-1) relative to s (higham2002accuracy, Eq. 4.4), which moves x
    # by at most 2 gamma_(N-1) x / (1 - gamma_(N-1)).  The distribution has
    # slope at most (2/3) e^-x in x, and (2/3) x e^-x <= 2 / (3 e).
    g = gamma(len(quartets) - 1)
    bound = 2.0 * g / (1.0 - g) * 2.0 / (3.0 * math.e) + 4.0 * (U_F + U64)
    assert np.all(np.abs(got - want) <= bound)


def test_tree_distributions_are_uniform_when_every_edge_is_zero():
    topology = np.array([-1, -1], dtype=np.int8)
    zero = np.zeros(2)
    got = qm.tree_distributions(topology, zero, zero, K)
    assert np.all(got == 1.0 / 3.0)


# -- the sample -----------------------------------------------------------------

def test_sample_is_the_reference_sample():
    taxa = list(range(3, 300, 2))
    sample = QuartetSample(taxa)
    assert np.array_equal(sample.quartets, qr.sample(taxa, QUARTET_N, QUARTET_SALT))
    small = QuartetSample(taxa[::-1] + taxa[:5], n=500, salt=7)
    assert np.array_equal(small.quartets, qr.sample(taxa, 500, 7))


@pytest.mark.parametrize("m", [0, 3, 4, 5, 8, 26, 27, 32, 33, 64, 100, 128,
                               1000, 4096, 5000])
@pytest.mark.parametrize("n", [1, 37, 16384])
def test_compiled_sample_equals_the_reference_sample(m, n):
    """Rows equal bit for bit, for m < 4, C(m, 4) <= n, m a power of two
    (where the bounded draw rejects no word), and large m."""
    rng = np.random.default_rng(1000 * m + n)
    for salt in (0, 7, QUARTET_SALT):
        taxa = rng.choice(70000, size=m, replace=False).tolist()
        got = qm.sample_rows(taxa, n, salt)
        want = qr.sample(taxa, n, salt)
        assert got.dtype == np.int64 and got.shape == want.shape
        assert np.array_equal(got, want)


def test_fewer_quartets_than_n_uses_each_quartet_once():
    rng = np.random.default_rng(7)
    table = TaxonTable()
    t1 = make_tree(12, rng, table)
    t2 = make_tree(12, rng, table)
    taxa = global_taxa(t1)
    sample = QuartetSample(taxa)
    assert len(sample.quartets) == math.comb(12, 4)
    assert len({tuple(r) for r in sample.quartets.tolist()}) == math.comb(12, 4)
    metric = QuartetMetric(k=K)
    d, _ = metric(t1, t2)
    want = qr.distance(t1, t2, qr.sample(taxa, QUARTET_N, QUARTET_SALT), K)
    n = len(sample.quartets)
    edges = max(t1.n_nodes, t2.n_nodes) - 1
    assert abs(d - want) <= distance_bound(d, want, n, edges, QUARTET_RHO)


# -- the distance -----------------------------------------------------------------

#: (taxa, sample size, share of zero edges, internal factor, k, rho).
DISTANCE_CASES = [
    (5, 100, 0.0, 1.0, K, QUARTET_RHO),
    (8, 100, 0.2, 1.0, K, 0.3),
    (30, 1000, 0.1, 1.0, K, QUARTET_RHO),
    (64, 1000, 0.1, 1.0, 1e3, QUARTET_RHO),
    (64, 1000, 0.1, 30.0, K, 0.5),
    (64, 1000, 0.1, 1e-9, K, QUARTET_RHO),
    (128, 500, 0.3, 1.0, K, 1.0),
    (512, 200, 0.1, 1.0, K, QUARTET_RHO),
]


@pytest.mark.parametrize("n_taxa,n,zero_fraction,factor,k,rho", DISTANCE_CASES)
def test_distance_matches_the_reference(n_taxa, n, zero_fraction, factor, k, rho):
    rng = np.random.default_rng(1000 + n_taxa + n)
    table = TaxonTable()
    t1 = make_tree(n_taxa, rng, table, zero_fraction, factor)
    t2 = make_tree(n_taxa, rng, table, zero_fraction, factor)
    sample = QuartetSample(global_taxa(t1), n=n)
    metric = QuartetMetric(k=k, rho=rho, sample=sample)
    d, quality = metric(t1, t2)
    want = qr.distance(t1, t2, sample.quartets, k, rho)
    edges = max(t1.n_nodes, t2.n_nodes) - 1
    assert abs(d - want) <= distance_bound(d, want, len(sample.quartets), edges, rho)
    assert 0.0 <= quality <= 1.0


def test_distance_on_shared_taxa_uses_the_reference_sample():
    """Without a sample, the metric samples the taxa that the trees share."""
    rng = np.random.default_rng(8)
    table = TaxonTable()
    t1 = make_tree(40, rng, table)
    t2 = make_tree(40, rng, table)
    shared = sorted(set(global_taxa(t1)) & set(global_taxa(t2)))
    d, quality = QuartetMetric(k=K)(t1, t2)
    given = QuartetMetric(k=K, sample=QuartetSample(shared))
    assert np.array_equal(given.sample.quartets,
                          qr.sample(shared, QUARTET_N, QUARTET_SALT))
    assert given(t1, t2) == (d, quality)


def test_distance_on_partly_shared_taxa():
    """Two trees that share some taxa are compared on the shared taxa."""
    rng = np.random.default_rng(9)
    table = TaxonTable()
    t1 = make_tree(20, rng, table)
    # A second tree with six of its taxa renamed, so that the trees share
    # fourteen.
    newick_text = newick(random_topology(20, rng),
                         lambda leaf: float(rng.exponential(0.1)))
    for i in range(14, 20):
        newick_text = newick_text.replace(f"t{i}:", f"u{i}:")
    t3 = read_tree(newick_text, table, from_string=True)
    shared = sorted(set(global_taxa(t1)) & set(global_taxa(t3)))
    assert len(shared) == 14
    d, _ = QuartetMetric(k=K)(t1, t3)
    q = qr.sample(shared, QUARTET_N, QUARTET_SALT)
    want = qr.distance(t1, t3, q, K)
    edges = max(t1.n_nodes, t3.n_nodes) - 1
    assert abs(d - want) <= distance_bound(d, want, len(q), edges, QUARTET_RHO)


def test_fewer_than_four_shared_taxa_gives_no_distance():
    table = TaxonTable()
    t1 = read_tree("((a:1,b:1):1,(c:1,d:1):1);", table, from_string=True)
    t2 = read_tree("((a:1,b:1):1,(e:1,f:1):1);", table, from_string=True)
    d, quality = QuartetMetric(k=K)(t1, t2)
    assert math.isnan(d) and quality == 0.0


def test_doubling_every_edge_gives_distance_zero_exactly():
    rng = np.random.default_rng(10)
    tree = make_tree(40, rng, TaxonTable())
    metric = QuartetMetric(k=K, sample=QuartetSample(global_taxa(tree), n=2000))
    assert metric(tree, scaled(tree, 2.0))[0] == 0.0
    assert QuartetMetric(k=K)(tree, scaled(tree, 2.0))[0] == 0.0


def test_rescaling_by_two_and_a_half_is_within_the_rounding_bound():
    """The bound of the reference test of the same name: the computed x of T
    is x (1 + d1) and that of 2.5 T is x (1 + d2), with |d1| <= delta_1 =
    gamma_(N-1) + 2 gamma_(k_e-1) + 4u and |d2| <= delta_2 = delta_1 + 2u
    (docs/theory/algebra/lin1991divergence-higham2002accuracy-quartet-mean-
    length-sensitivity.py, section 6b).  The order of the sums does not enter
    the bound."""
    rng = np.random.default_rng(11)
    tree = make_tree(40, rng, TaxonTable())
    big = scaled(tree, 2.5)
    sample = QuartetSample(global_taxa(tree), n=2000)
    n = len(sample.quartets)
    k_e = tree.n_nodes - 1
    delta_1 = gamma(n - 1) + 2.0 * gamma(k_e - 1) + 4.0 * U64
    delta_2 = delta_1 + 2.0 * U64
    x1 = qm.scaled_lengths(*qm.quartet_columns(tree, sample.quartets)[1:], K)
    x2 = qm.scaled_lengths(*qm.quartet_columns(big, sample.quartets)[1:], K)
    assert np.all(np.abs(x1 - x2)
                  <= (delta_1 + delta_2) * np.minimum(x1, x2) / (1.0 - delta_2))
    d, _ = QuartetMetric(k=K, sample=sample)(tree, big)
    assert d * d <= quartet_squared_distance_error(n, "float64", 0.0, k_e)


def test_distance_is_symmetric_bit_for_bit():
    rng = np.random.default_rng(12)
    table = TaxonTable()
    t1 = make_tree(50, rng, table)
    t2 = make_tree(50, rng, table)
    metric = QuartetMetric(k=K, rho=0.25)
    assert metric(t1, t2) == metric(t2, t1)


# -- the metric object --------------------------------------------------------------

def test_quartet_metric_is_a_tree_metric():
    assert isinstance(QuartetMetric(k=K), TreeMetric)


def test_k_is_required_and_keyword_only():
    with pytest.raises(TypeError):
        QuartetMetric()
    with pytest.raises(TypeError):
        QuartetMetric(K)


def test_from_anchors_agrees_with_the_reference_scale_constant():
    """The compiled k_F and the reference k_F are each within the bound of
    the reference tests of the exact value: the error of each ratio
    s_A / cbar_A (ratio_error), the error of the geometric mean, and u for
    the product with x*.  The geometric mean of ratios with relative errors
    up to e has a relative error up to e to first order.  So the two values
    differ by at most twice that bound."""
    from tests.test_quartet_reference import geometric_mean_error, ratio_error

    rng = np.random.default_rng(13)
    table = TaxonTable()
    anchors = [make_tree(n, rng, table, 0.1) for n in (12, 30, 45)]
    metric = QuartetMetric.from_anchors(anchors, n=800, salt=5, rho=0.2)
    reference = qr.scale_constant(anchors, n=800, salt=5)
    ratios = []
    for tree in anchors:
        rows = qr.sample(global_taxa(tree), 800, 5)
        columns = [qr.column(tree, row) for row in rows]
        ratios.append(sum(c + p for _, c, p in columns)
                      / sum(c for _, c, _ in columns))
    edges = max(t.n_nodes for t in anchors) - 1
    one = ratio_error(800, edges) + geometric_mean_error(ratios) + U64
    assert abs(metric.k - reference) <= 2.0 * one * max(metric.k, reference)
    assert metric.rho == 0.2


def test_from_anchors_is_deterministic():
    rng = np.random.default_rng(14)
    table = TaxonTable()
    anchors = [make_tree(n, rng, table, 0.1) for n in (12, 30, 45)]
    first = QuartetMetric.from_anchors(anchors, n=800, salt=5)
    assert QuartetMetric.from_anchors(anchors, n=800, salt=5).k == first.k
    assert QuartetMetric.from_anchors(anchors[::-1], n=800, salt=5).k == first.k


def test_with_sample_keeps_k_and_rho():
    sample = QuartetSample(range(10), n=50)
    metric = QuartetMetric(k=3.0, rho=0.4).with_sample(sample)
    assert metric.k == 3.0 and metric.rho == 0.4 and metric.sample is sample


# -- quality ------------------------------------------------------------------------

def jsd_error(j: float) -> float:
    """The float64 error of one divergence from given distributions
    (endres2003metric-hellinger1909begrundung-quartet-reference-forms.py,
    section 3c): (3 / ln 2 + 8) u + 2 u_f + (u_f + u) J."""
    return (3.0 / math.log(2.0) + 8.0) * U64 + 2.0 * U_F + (U_F + U64) * j


def reference_baseline(x1, x2):
    """The plug-in baseline (1/N^2) sum_q sum_q' B(x1_q, x2_q') of the
    quality-baseline derivation, with B = (J_same + 2 J_diff) / 3 from the
    reference distributions and divergence.  A quartet with x = 0 gets the
    distribution of an unresolved quartet.  Returns the mean and a bound on
    the rounding error of one implementation of it."""
    def dist(t, x):
        return qr.distribution(t if x > 0.0 else qr.UNRESOLVED, x)

    total, error = 0.0, 0.0
    for a in x1:
        p = dist(0, a)
        for b in x2:
            j_same = qr.jsd_bits(p, dist(0, b))
            j_diff = qr.jsd_bits(p, dist(1, b))
            total += (j_same + 2.0 * j_diff) / 3.0
            error += (jsd_error(j_same) + 2.0 * jsd_error(j_diff)) / 3.0
    n2 = len(x1) * len(x2)
    return total / n2, error / n2


def test_quality_is_one_for_identical_trees():
    rng = np.random.default_rng(14)
    tree = make_tree(40, rng, TaxonTable())
    assert QuartetMetric(k=K)(tree, copy.deepcopy(tree))[1] == 1.0


def test_quality_is_one_for_two_star_trees():
    """B(0, 0) = 0, so the baseline is zero only when both trees leave every
    sampled quartet unresolved.  The trees are then equal on the sample."""
    rng = np.random.default_rng(15)
    table = TaxonTable()
    s1 = make_tree(20, rng, table, 0.0, 0.0)
    s2 = make_tree(20, rng, table, 0.0, 0.0)
    metric = QuartetMetric(k=K)
    d, quality = metric(s1, s2)
    assert d == 0.0 and quality == 1.0
    assert metric.terms(s1, s2).baseline == 0.0


def test_baseline_is_zero_when_every_length_is_zero():
    """At x = 0 the baseline uses the uniform distribution, 1/3 for each type,
    as the metric does for an unresolved quartet.  So B(0, 0) is exactly 0."""
    assert qm.unrelated_baseline(np.zeros(5), np.zeros(7)) == 0.0
    assert reference_baseline(np.zeros(5), np.zeros(7))[0] == 0.0


@pytest.mark.parametrize("factor", [1.0, 1e-9, 30.0])
def test_baseline_matches_the_reference_divergence(factor):
    """The kernel and the reference compute the same distributions from the
    same x, with the same exp.  Each computed divergence is within jsd_error
    of the exact divergence of those distributions, so the two means differ
    by at most twice the mean error, plus two summations of N^2 terms
    (gamma_(N^2 - 1) each) and two roundings of B and of the mean."""
    rng = np.random.default_rng(16)
    table = TaxonTable()
    t1 = make_tree(30, rng, table, 0.1, factor)
    t2 = make_tree(30, rng, table, 0.1, factor)
    sample = QuartetSample(global_taxa(t1), n=60)
    x1 = qm.scaled_lengths(*qm.quartet_columns(t1, sample.quartets)[1:], K)
    x2 = qm.scaled_lengths(*qm.quartet_columns(t2, sample.quartets)[1:], K)
    got = qm.unrelated_baseline(x1, x2)
    want, error = reference_baseline(x1, x2)
    n2 = len(x1) * len(x2)
    rounding = 2.0 * (gamma(n2 - 1) + 4.0 * U64) * max(got, want)
    assert abs(got - want) <= 2.0 * error + rounding


def test_quality_is_one_minus_shape_over_baseline():
    """Two trees of one topology with different edge lengths are related, so
    their quality lies strictly between 0 and 1."""
    rng = np.random.default_rng(17)
    t1 = make_tree(30, rng, TaxonTable(), 0.1)
    t2 = copy.deepcopy(t1)
    t2.edge_len = t1.edge_len * rng.uniform(0.2, 5.0, size=t1.edge_len.shape)
    metric = QuartetMetric(k=K, rho=0.5)
    terms = metric.terms(t1, t2)
    d, quality = metric(t1, t2)
    assert quality == min(1.0, max(0.0, 1.0 - terms.shape / terms.baseline))
    assert d == math.sqrt(0.5 * terms.shape + 0.5 * terms.rate)
    assert d == metric.distance(t1, t2)
    assert 0.0 < quality < 1.0


# -- the quality floor ----------------------------------------------------------
#
# docs/theory/algebra/hubert1976quadratic-hoeffding1951combinatorial-quartet-
# quality-floor.py: q_min = sqrt((1 - delta)/delta) sqrt(V_pair + V_quartet) / E0,
# V_pair = (9/8) tr(Delta' M1 Delta M2) / (m (m - 3)).

PAIRS_OF_TYPE = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
POSITION_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def floor_reference(quartets, n_taxa, top1, x1, top2, x2, delta):
    """The floor of the derivation from the reference divergences, with one
    group for each distinct x, and float64 bounds on its difference from
    another implementation of the same formula.

    The bounds add, for the two implementations: e = jsd_error(1) for each
    divergence (each J <= 1), gamma_N for each sum over quartets, and
    gamma_(F1 F2 + 2) for each bilinear form h1' Delta h2.  They carry these
    to the trace, to V_quartet and to the square root, to first order, with
    the error of E0 from reference_baseline.

    Returns
    -------
    dict
        floor, floor_bound, v_pair, v_pair_bound.
    """
    taxa = sorted({int(t) for row in quartets for t in row})
    index = {t: i for i, t in enumerate(taxa)}
    pairs = {}
    n = len(quartets)

    def histograms(topology, x, scale):
        values = sorted({float(v) for v, t in zip(x, topology) if t >= 0})
        col = {v: i for i, v in enumerate(values)}
        rows = {}
        for row, t, v in zip(quartets, topology, x):
            if t < 0:
                continue
            for i, j in POSITION_PAIRS:
                key = (index[int(row[i])], index[int(row[j])])
                pairs.setdefault(key, len(pairs))
                p = (1.0 if (i, j) in PAIRS_OF_TYPE[t] else 0.0) - 1.0 / 3.0
                rows.setdefault(key, {}).setdefault(col[float(v)], []).append(scale * p)
        return values, rows

    v1, r1 = histograms(top1, x1, 1.0 / n)
    v2, r2 = histograms(top2, x2, math.comb(n_taxa, 2) / (6.0 * n))
    H1 = np.zeros((len(pairs), len(v1)))
    H2 = np.zeros((len(pairs), len(v2)))
    A1 = np.zeros_like(H1)
    A2 = np.zeros_like(H2)
    for rows, H, A in ((r1, H1, A1), (r2, H2, A2)):
        for key, cols in rows.items():
            for c, terms in cols.items():
                H[pairs[key], c] = math.fsum(terms)
                A[pairs[key], c] = sum(abs(t) for t in terms)
    delta_m = np.array([[qr.jsd_bits(qr.distribution(0, a), qr.distribution(1, b))
                         - qr.jsd_bits(qr.distribution(0, a), qr.distribution(0, b))
                         for b in v2] for a in v1]).reshape(len(v1), len(v2))
    G = H1 @ delta_m @ H2.T
    trace = 4.0 * float(np.sum(G * G))
    scale = 9.0 / 8.0 / (n_taxa * (n_taxa - 3))
    v_pair = scale * trace

    e = jsd_error(1.0)
    a1 = A1.sum(axis=1)
    a2 = A2.sum(axis=1)
    c = 2.0 * (2.0 * e + 2.0 * gamma(n) + gamma(len(v1) * len(v2) + 2))
    dg = c * np.outer(a1, a2)
    d_trace = (4.0 * float(np.sum(2.0 * np.abs(G) * dg + dg * dg))
               + 2.0 * gamma(len(pairs) ** 2 + 2) * trace)
    d_pair = scale * d_trace + 4.0 * U64 * v_pair

    u1, w1 = np.unique(np.asarray(x1), return_counts=True)
    u2, w2 = np.unique(np.asarray(x2), return_counts=True)

    def dist(t, v):
        return qr.distribution(t if v > 0.0 else qr.UNRESOLVED, v)

    def quartet_variance(ua, wa_, ub, wb_):
        total = 0.0
        for a, wa in zip(ua, wa_):
            first = second = 0.0
            for b, wb in zip(ub, wb_):
                js = qr.jsd_bits(dist(0, a), dist(0, b))
                jd = qr.jsd_bits(dist(0, a), dist(1, b))
                first += wb * (js + 2.0 * jd) / 3.0
                second += wb * (js * js + 2.0 * jd * jd) / 3.0
            first /= n
            second /= n
            total += wa * max(second - first * first, 0.0)
        return total / (n * n)

    v_quartet = max(quartet_variance(u1, w1, u2, w2), quartet_variance(u2, w2, u1, w1))
    g_n = gamma(n + 4)
    d_quartet = 2.0 * (5.0 * e + 3.0 * g_n) / n + 2.0 * g_n * v_quartet

    e0, e0_error = reference_baseline(x1, x2)
    e0_bound = 2.0 * e0_error + 2.0 * (gamma(n * n - 1) + 4.0 * U64) * e0
    v = v_pair + v_quartet
    floor = math.sqrt((1.0 - delta) / delta) * math.sqrt(v) / e0
    rel = (d_pair + d_quartet) / (2.0 * v) + e0_bound / e0 + 8.0 * U64
    return {"floor": floor, "floor_bound": rel * floor,
            "v_pair": v_pair, "v_pair_bound": d_pair}


def floor_inputs(t1, t2, sample):
    top1, c1, p1 = qm.quartet_columns(t1, sample.quartets)
    top2, c2, p2 = qm.quartet_columns(t2, sample.quartets)
    return (top1, qm.scaled_lengths(c1, p1, K), top2, qm.scaled_lengths(c2, p2, K))


@pytest.mark.parametrize("n_taxa,n", [(30, 300), (8, QUARTET_N)])
def test_floor_matches_the_reference(n_taxa, n):
    """The library floor agrees with the reference floor within the stated
    float64 bound.  At 8 taxa the sample holds every one of the 70 quartets,
    fewer than N."""
    rng = np.random.default_rng(31)
    table = TaxonTable()
    t1 = make_tree(n_taxa, rng, table, 0.1)
    t2 = make_tree(n_taxa, rng, table, 0.1)
    sample = QuartetSample(global_taxa(t1), n=n)
    assert len(sample) == min(n, math.comb(n_taxa, 4))
    top1, x1, top2, x2 = floor_inputs(t1, t2, sample)
    e0 = qm.unrelated_baseline(x1, x2)
    got = qm.quality_floor(sample.quartets, n_taxa, top1, x1, top2, x2, e0)
    ref = floor_reference(sample.quartets, n_taxa, top1, x1, top2, x2,
                          QUARTET_QUALITY_DELTA)
    assert 0.0 < got < math.inf
    assert abs(got - ref["floor"]) <= ref["floor_bound"]


def test_floor_is_inf_for_two_star_trees():
    """When E0 = 0 the metric reads no resolved quartet in either tree, so
    the floor is infinite and the pair does not pass."""
    rng = np.random.default_rng(32)
    table = TaxonTable()
    s1 = make_tree(20, rng, table, 0.0, 0.0)
    s2 = make_tree(20, rng, table, 0.0, 0.0)
    result = QuartetMetric(k=K).assess(s1, s2)
    assert result.quality == 1.0
    assert result.floor == math.inf
    assert not result.passes


def test_identical_trees_pass_the_floor():
    """Identical trees have quality 1 and a finite floor below 1."""
    rng = np.random.default_rng(33)
    tree = make_tree(40, rng, TaxonTable(), 0.1)
    result = QuartetMetric(k=K).assess(tree, copy.deepcopy(tree))
    assert result.quality == 1.0
    assert 0.0 < result.floor < 1.0
    assert result.passes


def test_assess_reuses_the_terms_of_the_pair():
    """assess gives the distance and quality of a call, and the floor of
    quality_floor on the columns of the pair's sample."""
    rng = np.random.default_rng(34)
    table = TaxonTable()
    t1 = make_tree(30, rng, table, 0.1)
    t2 = make_tree(30, rng, table, 0.1)
    metric = QuartetMetric(k=K, n=500)
    result = metric.assess(t1, t2)
    assert (result.distance, result.quality) == metric(t1, t2)
    sample = QuartetSample(global_taxa(t1), n=500)
    top1, x1, top2, x2 = floor_inputs(t1, t2, sample)
    floor = qm.quality_floor(sample.quartets, 30, top1, x1, top2, x2,
                             qm.unrelated_baseline(x1, x2))
    assert result.floor == floor
    assert result.passes == (result.quality > result.floor)


def test_floor_is_symmetric_in_the_two_trees():
    """The floor does not depend on the order of the trees.  The function
    puts the two trees in one fixed order before it computes V_pair, and
    V_quartet is the larger of its values for the two orders.  So the
    floor and both variances are equal, not only close."""
    rng = np.random.default_rng(35)
    table = TaxonTable()
    t1 = make_tree(30, rng, table, 0.1, 3.0)
    t2 = make_tree(30, rng, table, 0.1, 0.3)
    sample = QuartetSample(global_taxa(t1), n=300)
    top1, x1, top2, x2 = floor_inputs(t1, t2, sample)
    assert qm.floor_variances(sample.quartets, 30, top1, x1, top2, x2) \
        == qm.floor_variances(sample.quartets, 30, top2, x2, top1, x1)
    metric = QuartetMetric(k=K, n=300)
    assert metric.assess(t1, t2).floor == metric.assess(t2, t1).floor


def _floor_variances_unshared(quartets, n_taxa, top1, x1, top2, x2,
                              bins=qm.QUARTET_FLOOR_BINS):
    """floor_variances as it was before it shared np.unique, the
    distributions and the length groups: each part computes its own."""
    q = np.ascontiguousarray(quartets, dtype=np.int64)
    n, m = q.shape[0], int(n_taxa)
    t1, t2 = np.asarray(top1, dtype=np.int8), np.asarray(top2, dtype=np.int8)
    x1, x2 = np.asarray(x1, dtype=np.float64), np.asarray(x2, dtype=np.float64)
    if (x1.tobytes(), t1.tobytes()) > (x2.tobytes(), t2.tobytes()):
        t1, x1, t2, x2 = t2, x2, t1, x1
    taxa = np.unique(q)
    pos = np.searchsorted(taxa, q)
    k = taxa.shape[0]
    pair_index = np.stack([pos[:, i] * (2 * k - pos[:, i] - 1) // 2
                           + (pos[:, j] - pos[:, i] - 1)
                           for i, j in qm._POSITION_PAIRS], axis=1)
    n_pairs = k * (k - 1) // 2
    v_pair = 0.0
    if np.any(t1 >= 0) and np.any(t2 >= 0):
        M1, g1 = qm._pair_gram(pair_index, n_pairs, t1, x1, 1.0 / n, bins)
        M2, g2 = qm._pair_gram(pair_index, n_pairs, t2, x2,
                               math.comb(m, 2) / (6.0 * n), bins)
        o1, b1 = qm._baseline_distribution(g1)
        o2, b2 = qm._baseline_distribution(g2)
        contrast = qm._type_contrast_kernel(o1, b1, o2, b2)
        trace = float(np.sum((contrast.T @ M1 @ contrast) * M2))
        v_pair = 9.0 / 8.0 * trace / (m * (m - 3))

    def variance(x_rows, x_cols):
        u1, w1 = np.unique(x_rows, return_counts=True)
        u2, w2 = np.unique(x_cols, return_counts=True)
        o1, b1 = qm._baseline_distribution(u1)
        o2, b2 = qm._baseline_distribution(u2)
        first, second = qm._row_moments_kernel(o1, b1, o2, b2,
                                               w2.astype(np.float64))
        v = np.maximum(second - first * first, 0.0)
        return float(np.sum(w1 * v)) / (n * n)

    return v_pair, max(variance(x1, x2), variance(x2, x1))


@pytest.mark.parametrize("seed, zero_fraction, factor, n, bins", [
    (40, 0.1, 1.0, 500, 2048), (41, 0.3, 3.0, 2000, 2048),
    (42, 0.0, 0.3, 4000, 64), (43, 0.5, 1.0, 300, 2048),
    (44, 0.0, 0.0, 500, 2048)])
def test_shared_floor_parts_change_no_bit(seed, zero_fraction, factor, n, bins):
    rng = np.random.default_rng(seed)
    table = TaxonTable()
    t1 = make_tree(40, rng, table, zero_fraction, factor)
    t2 = make_tree(40, rng, table, 0.1)
    sample = QuartetSample(global_taxa(t1), n=n)
    top1, x1, top2, x2 = floor_inputs(t1, t2, sample)
    assert qm.floor_variances(sample.quartets, 40, top1, x1, top2, x2, bins) \
        == _floor_variances_unshared(sample.quartets, 40, top1, x1, top2, x2,
                                     bins)


@pytest.mark.parametrize("seed", [100, 101, 102])
def test_floor_of_a_resolved_tree_and_a_star_tree(seed):
    """A star tree gives the uniform distribution to every quartet.  Against
    a resolved tree, the divergence of each quartet then does not depend on
    the type, so each variance over the star tree is 0, and a computed
    difference second - first^2 can round below 0.  The floor is finite, is
    the same in both orders, and is larger than 0 because the variance over
    the resolved tree is not 0."""
    rng = np.random.default_rng(seed)
    table = TaxonTable()
    star = make_tree(30, rng, table, 0.0, 0.0)
    resolved = make_tree(30, rng, table, 0.1)
    metric = QuartetMetric(k=K)
    a = metric.assess(resolved, star)
    b = metric.assess(star, resolved)
    assert a.floor == b.floor
    assert 0.0 < a.floor < math.inf


def test_floor_bins_group_lengths_when_values_are_many():
    """With fewer bins than distinct lengths the floor uses binned lengths.
    With at least as many bins as distinct lengths it is the exact floor."""
    rng = np.random.default_rng(36)
    table = TaxonTable()
    t1 = make_tree(30, rng, table, 0.1)
    t2 = make_tree(30, rng, table, 0.1)
    sample = QuartetSample(global_taxa(t1), n=300)
    top1, x1, top2, x2 = floor_inputs(t1, t2, sample)
    e0 = qm.unrelated_baseline(x1, x2)
    exact = qm.quality_floor(sample.quartets, 30, top1, x1, top2, x2, e0, bins=10 ** 6)
    default = qm.quality_floor(sample.quartets, 30, top1, x1, top2, x2, e0)
    binned = qm.quality_floor(sample.quartets, 30, top1, x1, top2, x2, e0, bins=4)
    assert exact == default
    assert binned != exact and 0.0 < binned < math.inf
