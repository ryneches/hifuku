"""Tests of the pure Python reference of the quartet Jensen-Shannon distance.

The reference is the root of the validation chain: the numba kernels are
checked against it, and the device kernels against the numba kernels.  So the
reference itself is checked here against methods that share no code with it:

- The quartet columns against exact path lengths and the four-point condition,
  by a climb to the root on small trees and by the Euler-tour oracle of
  ``tests/quartet_oracle.py`` on 64-taxon trees.
- The scale, the mapping and the divergence against the closed forms of the
  derivations in ``docs/theory/algebra``.
- The distance against the metric axioms, the scale invariance and the
  rounding bound of the mean-length derivation.
- The quartet sample against the SplitMix64 reference output and the sample
  contract that the JavaScript port will follow.

Ref: estabrook1985comparison (quartets, p. 196; the classes of p. 197).
Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence in bits).
Ref: higham2002accuracy (Lemma 3.1, gamma_n; Eq. 4.4, recursive summation).
"""
from __future__ import annotations

import copy
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from hifuku.constants import QUARTET_RHO, QUARTET_SALT, QUARTET_X_STAR
from hifuku.metric import quartet_reference as qr
from hifuku.taxa import TaxonTable
from hifuku.tree_io import leaf_value, read_tree
from hifuku.wgsl.xoroshiro import _splitmix64
from tests.quartet_oracle import QuartetOracle, oracle_column

U64 = 2.0 ** -53            # unit roundoff of float64
KAPPA = 0.5 * math.log2(3.0) - 1.0 / 3.0   # JSD of resolved against unresolved


def gamma(k: int) -> float:
    """``gamma_k = k u / (1 - k u)`` in float64.  Ref: higham2002accuracy."""
    return k * U64 / (1.0 - k * U64)


# -- rounding bounds ---------------------------------------------------------
#
# The bounds below are first order in u.  They come from section 3 of
# docs/theory/algebra/endres2003metric-hellinger1909begrundung-quartet-
# reference-forms.py and section 6 of docs/theory/algebra/
# lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py.

#: The relative error of the C library functions exp, log, log1p and cosh.
#: Underived: the C library documents these as accurate to below one unit in
#: the last place, which is a relative error below 2u.
U_F = 2.0 * U64

# G_max, the maximum of G(x) = (x/3) e^-x (a + b x), a = 2 log2 3,
# b = 1 / ln 2 (mean-length script, section 4).  G'(x) is (e^-x / 3) times
# a + (2b - a) x - b x^2, which has one positive root.
_A, _B = 2.0 * math.log2(3.0), 1.0 / math.log(2.0)
_X_MAX = (-(_A - 2 * _B) + math.sqrt((_A - 2 * _B) ** 2 + 4 * _A * _B)) / (2 * _B)
G_MAX = _X_MAX / 3.0 * math.exp(-_X_MAX) * (_A + _B * _X_MAX)


def scale_error(n: int, k: int) -> float:
    """delta: the relative error of a computed scaled length, for a sample of
    n quartets and central paths of at most k edges (mean-length script,
    section 6b): gamma_(n-1) + 2 gamma_(k-1) + 3u."""
    return gamma(n - 1) + 2.0 * gamma(k - 1) + 3.0 * U64


def rate_error(n: int, k: int) -> float:
    """sigma: the relative error of a computed mean quartet length (forms
    script, section 3f): gamma_(n-1) + gamma_(k-1) + 2u."""
    return gamma(n - 1) + gamma(k - 1) + 2.0 * U64


def jsd_error(j: float) -> float:
    """The error of jsd_bits for given distributions (forms script, section
    3c): (3 / ln 2 + 8) u + 2 u_f + (u_f + u) JSD."""
    return (3.0 / math.log(2.0) + 8.0) * U64 + 2.0 * U_F + (U_F + U64) * j


def entropy_form_error() -> float:
    """The error of H((p+q)/2) - (H(p) + H(q))/2 as the tests compute it.

    Each H sums three terms v log2 v, each with error (u_f + u) |v log2 v|,
    and the sum adds gamma_2 times their total, which is H <= log2 3.  So
    each H has error (u_f + 3u) log2 3.  The rounding of m = (p + q)/2 changes
    H(m) by at most u sum_k m_k |log2 m_k + 1/ln 2| <= u (log2 3 + 1/ln 2).
    The sum H(p) + H(q) and the final subtraction add u log2 3 each.  In all,
    (2 u_f + 9u) log2 3 + u / ln 2.
    """
    return (2.0 * U_F + 9.0 * U64) * math.log2(3.0) + U64 / math.log(2.0)


def squared_distance_error(d2: float, n: int, k: int, rho: float) -> float:
    """The error of a computed d^2 for a sample of n quartets and trees of at
    most k + 1 nodes (forms script, section 3g):
    (gamma_(n-1) + 10u + u_f) d^2 + (1 - rho) A + rho B, with
    A = (3/ln 2 + 14) u + 6 u_f + G_max (delta_1 + delta_2) and
    B = (sigma_1 + sigma_2)/4 + 2u."""
    a = ((3.0 / math.log(2.0) + 14.0) * U64 + 6.0 * U_F
         + G_MAX * 2.0 * scale_error(n, k))
    b = 2.0 * rate_error(n, k) / 4.0 + 2.0 * U64
    return (gamma(n - 1) + 10.0 * U64 + U_F) * d2 + (1.0 - rho) * a + rho * b


def distance_error(d: float, n: int, k: int, rho: float) -> float:
    """The error of a computed d: |Delta d^2| / (2d) + u d (forms script,
    section 3h).  At d = 0 the computed d is at most sqrt(|Delta d^2|)."""
    dd2 = squared_distance_error(d * d, n, k, rho)
    if d == 0.0:
        return math.sqrt(dd2)
    return dd2 / (2.0 * d) + U64 * d


#: The error of KAPPA as computed above: log2 3 (u_f) times 1/2, the division
#: 1/3 (u, on a value of 1/3), and the subtraction (u, on a value below 1/2).
KAPPA_ERROR = 0.5 * math.log2(3.0) * U_F + U64 / 3.0 + U64 / 2.0


# -- trees ------------------------------------------------------------------

def _rooted_topologies(leaves):
    if len(leaves) == 1:
        yield leaves[0]
        return
    *rest, new = leaves
    for t in _rooted_topologies(rest):
        yield from _insert(t, new)


def _insert(t, leaf):
    yield (t, leaf)
    if isinstance(t, tuple):
        left, right = t
        for sub in _insert(left, leaf):
            yield (sub, right)
        for sub in _insert(right, leaf):
            yield (left, sub)


def unrooted_topologies(n):
    """Every unrooted binary topology on t0 to t(n-1), t0 joined at the root."""
    names = [f"t{i}" for i in range(n)]
    for t in _rooted_topologies(names[1:]):
        yield (t, names[0])


def random_topology(n, rng):
    nodes = [f"t{i}" for i in range(n)]
    while len(nodes) > 2:
        i, j = sorted(rng.choice(len(nodes), size=2, replace=False))
        b = nodes.pop(j)
        a = nodes.pop(i)
        nodes.append((a, b))
    return (nodes[0], nodes[1])


def newick(t, lengths):
    def walk(x):
        body = f"({walk(x[0])},{walk(x[1])})" if isinstance(x, tuple) else x
        return f"{body}:{next(lengths)!r}"
    left, right = t
    return f"({walk(left)},{walk(right)});"


def make_tree(t, rng, table, zero_fraction=0.0):
    def lengths():
        while True:
            yield 0.0 if rng.random() < zero_fraction else float(rng.exponential(0.1))
    return read_tree(newick(t, lengths()), table, from_string=True)


def scaled(tree, factor):
    """A copy of the tree with every edge length times ``factor``."""
    out = copy.deepcopy(tree)
    out.edge_len = tree.edge_len * factor
    return out


def global_taxa(tree):
    return sorted(int(v) for v in tree.global_leaf_indices[:tree.n_leaves])


def all_quartets(tree):
    return np.array(list(itertools.combinations(global_taxa(tree), 4)),
                    dtype=np.int64)


def random_quartets(tree, n, rng):
    g = np.array(global_taxa(tree))
    rows = {tuple(sorted(int(v) for v in rng.choice(g, size=4, replace=False)))
            for _ in range(n)}
    return np.array(sorted(rows), dtype=np.int64)


# -- an exact brute force by a climb to the root ----------------------------

def climb_column(tree, quartet):
    """Exact (topology, central, pendant) from path lengths found by climbing.

    The path between two leaves meets at the first node on the climb from one
    leaf that is also on the climb from the other.  The four-point condition
    then gives the topology and the lengths, as in :mod:`tests.quartet_oracle`
    but without the Euler tour.
    """
    leaf_of = {int(tree.global_leaf_indices[i]): i for i in range(tree.n_leaves)}

    def up(v):
        out, acc = {}, Fraction(0)
        while v != -1:
            out[v] = acc
            if tree.parent[v] != -1:
                acc += Fraction(float(tree.edge_len[v]))
            v = int(tree.parent[v])
        return out

    def dist(u, v):
        pu = up(u)
        acc = Fraction(0)
        while v not in pu:
            acc += Fraction(float(tree.edge_len[v]))
            v = int(tree.parent[v])
        return acc + pu[v]

    a, b, c, d = (leaf_of[int(t)] for t in quartet)
    sums = [dist(a, b) + dist(c, d), dist(a, c) + dist(b, d),
            dist(a, d) + dist(b, c)]
    smallest, largest = min(sums), max(sums)
    central = (largest - smallest) / 2
    return (-1 if central == 0 else sums.index(smallest)), central, smallest


def assert_column_matches(tree, quartet, exact):
    """The reference column against an exact one.

    The topology must agree exactly.  The reference sums at most
    ``n_nodes - 1`` non-negative edge lengths in float64 for each length, so
    by recursive summation its error is at most gamma_(n_nodes - 2) times the
    exact sum (higham2002accuracy, Eq. 4.4).
    """
    topology, central, pendant = qr.column(tree, quartet)
    e_topology, e_central, e_pendant = exact
    assert topology == e_topology, (quartet, topology, e_topology)
    bound = gamma(tree.n_nodes - 2)
    assert abs(Fraction(central) - e_central) <= bound * e_central, quartet
    assert abs(Fraction(pendant) - e_pendant) <= bound * e_pendant, quartet
    if e_topology == -1:
        assert central == 0.0


# -- quartet columns ---------------------------------------------------------

@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_every_topology_against_climbed_path_lengths(n):
    rng = np.random.default_rng(n)
    for t in unrooted_topologies(n):
        tree = make_tree(t, rng, TaxonTable())
        for q in all_quartets(tree):
            assert_column_matches(tree, q, climb_column(tree, q))


@pytest.mark.parametrize("n", [5, 6, 7])
def test_every_topology_with_zero_length_edges(n):
    rng = np.random.default_rng(100 + n)
    for t in unrooted_topologies(n):
        tree = make_tree(t, rng, TaxonTable(), zero_fraction=0.4)
        for q in all_quartets(tree):
            assert_column_matches(tree, q, climb_column(tree, q))


def test_topology_codes_name_the_pairs():
    table = TaxonTable()
    for code, text in ((0, "((a:1,b:1):1,(c:1,d:1):1);"),
                       (1, "((a:1,c:1):1,(b:1,d:1):1);"),
                       (2, "((a:1,d:1):1,(b:1,c:1):1);")):
        tree = read_tree(text, table, from_string=True)
        q = sorted(table.index_of(x) for x in "abcd")
        assert qr.column(tree, q) == (code, 2.0, 4.0)


def test_polytomy_gives_an_unresolved_quartet():
    table = TaxonTable()
    tree = read_tree("(a:0.1,b:0.2,(c:0.3,d:0.4,e:0.5):0.6);", table,
                     from_string=True)
    q = sorted(table.index_of(x) for x in "acde")
    topology, central, _ = qr.column(tree, q)
    assert (topology, central) == (-1, 0.0)


def test_oracle_path_lengths_agree_with_the_climb():
    rng = np.random.default_rng(5)
    tree = make_tree(random_topology(12, rng), rng, TaxonTable(), zero_fraction=0.2)
    oracle = QuartetOracle(tree)
    for q in all_quartets(tree)[::7]:
        assert oracle.column(q) == climb_column(tree, q)
        assert oracle_column(tree, q) == climb_column(tree, q)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_against_the_lca_oracle_on_64_taxa(seed):
    rng = np.random.default_rng(seed)
    tree = make_tree(random_topology(64, rng), rng, TaxonTable(), zero_fraction=0.1)
    oracle = QuartetOracle(tree)
    for q in random_quartets(tree, 1500, rng):
        assert_column_matches(tree, q, oracle.column(q))


def test_restriction_does_not_change_a_quartet():
    """A restricted tree merges chains of edges, one rounding per merge, so
    each length of a quartet may differ by the summation bound of both trees."""
    rng = np.random.default_rng(7)
    table = TaxonTable()
    tree = make_tree(random_topology(40, rng), rng, table)
    keep = [f"t{i}" for i in sorted(rng.choice(40, size=15, replace=False))]
    small = tree.restrict(keep)
    bound = 2.0 * gamma(tree.n_nodes)
    for q in random_quartets(small, 400, rng):
        full = qr.column(tree, q)
        part = qr.column(small, q)
        assert full[0] == part[0]
        assert abs(full[1] - part[1]) <= bound * full[1]
        assert abs(full[2] - part[2]) <= bound * full[2]


def test_column_refuses_a_bad_quartet():
    table = TaxonTable()
    tree = read_tree("((a:1,b:1):1,(c:1,d:1):1);", table, from_string=True)
    q = sorted(table.index_of(x) for x in "abcd")
    with pytest.raises(ValueError):
        qr.column(tree, [q[1], q[0], q[2], q[3]])
    with pytest.raises(ValueError):
        qr.column(tree, [q[0], q[1], q[2], 999])


# -- scale, mapping and divergence ------------------------------------------

def test_scaled_lengths_have_mean_x_star():
    """Against exact fractions.  The central lengths are exact inputs, so the
    error is the sum of N terms (gamma_(N-1)) and three roundings: the
    division by N, the division by cbar and the product with x*."""
    central = [0.1, 0.0, 0.3, 0.25, 0.05]
    x = qr.scaled_lengths(central)
    cbar = sum(Fraction(c) for c in central) / len(central)
    bound = gamma(len(central) - 1) + 3.0 * U64
    assert x.dtype == np.float64
    for xq, c in zip(x, central):
        exact = Fraction(QUARTET_X_STAR) * Fraction(c) / cbar
        assert abs(Fraction(float(xq)) - exact) <= bound * exact
    assert x[1] == 0.0


def test_scaled_lengths_are_zero_when_every_central_length_is_zero():
    x = qr.scaled_lengths(np.zeros(6))
    assert np.array_equal(x, np.zeros(6))


def test_distribution_of_a_resolved_quartet():
    """The reference entries have relative errors eta = 3u + 2 u_f (type of
    the tree) and u_f + u (other types), by section 3d of the forms script.
    The test's f = 1 - (2/3) e^-x has the rounding of 2/3, exp, the product
    and the subtraction, and f >= 1/3, so its relative error is at most
    5u + 2 u_f.  Its e^-x / 3 has u_f + u.  The sum of the three reference
    entries adds gamma_2."""
    eta = 3.0 * U64 + 2.0 * U_F
    for topology in range(3):
        for x in (0.0, 0.3, QUARTET_X_STAR, 40.0, 1000.0):
            p = qr.distribution(topology, x)
            f = 1.0 - (2.0 / 3.0) * math.exp(-x)
            assert abs(p[topology] - f) <= (eta + 5.0 * U64 + 2.0 * U_F) * f
            others = [p[k] for k in range(3) if k != topology]
            assert others[0] == others[1]
            # (1 - f) / 2 = e^-x / 3, which keeps its relative precision where
            # f rounds to one.
            off = math.exp(-x) / 3.0
            assert abs(others[0] - off) <= 2.0 * (U_F + U64) * off
            assert abs(sum(p) - 1.0) <= eta + 2.0 * (U_F + U64) / 3.0 + gamma(2)


def test_distribution_of_an_unresolved_quartet_is_uniform():
    for x in (0.0, 1.0):
        assert list(qr.distribution(-1, x)) == [1.0 / 3.0] * 3


def test_jsd_limits():
    one = np.array([1.0, 0.0, 0.0])
    other = np.array([0.0, 1.0, 0.0])
    uniform = np.full(3, 1.0 / 3.0)
    assert qr.jsd_bits(one, one) == 0.0
    assert abs(qr.jsd_bits(one, other) - 1.0) <= jsd_error(1.0)
    # The uniform entries 1.0 / 3.0 carry a relative rounding u, which
    # changes the divergence by at most u (forms script, section 3d).
    j = qr.jsd_bits(one, uniform)
    assert abs(j - KAPPA) <= jsd_error(j) + U64 + KAPPA_ERROR


def test_jsd_agrees_with_the_entropy_form_and_is_symmetric():
    """Lengths up to 60 reach the range where e^-x / 3 is below u times an
    entry of order one."""
    rng = np.random.default_rng(3)
    h = lambda v: -sum(vk * math.log2(vk) for vk in v if vk > 0)  # noqa: E731
    for _ in range(400):
        p = qr.distribution(int(rng.integers(3)), float(rng.uniform(0.0, 60.0)))
        q = qr.distribution(int(rng.integers(-1, 3)), float(rng.uniform(0.0, 60.0)))
        m = (p + q) / 2.0
        entropy_form = h(m) - (h(p) + h(q)) / 2.0
        j = qr.jsd_bits(p, q)
        assert abs(j - entropy_form) <= jsd_error(j) + entropy_form_error()
        assert j == qr.jsd_bits(q, p)


def test_jsd_where_the_ratio_rounds_to_one():
    """For x above about 37, e^-x / 3 is below u times an entry of order one,
    so e = (p - q) / (p + q) rounds to exactly -1 or 1."""
    p = qr.distribution(0, 40.0)
    q = qr.distribution(1, 1.0)
    assert (p[1] - q[1]) / (p[1] + q[1]) == -1.0
    j = qr.jsd_bits(p, q)
    m = (p + q) / 2.0
    h = lambda v: -sum(vk * math.log2(vk) for vk in v if vk > 0)  # noqa: E731
    entropy_form = h(m) - (h(p) + h(q)) / 2.0
    assert math.isfinite(j)
    assert abs(j - entropy_form) <= jsd_error(j) + entropy_form_error()
    assert qr.jsd_bits(p, q) == qr.jsd_bits(q, p)
    assert qr.jsd_bits(p, p.copy()) == 0.0


def test_distance_with_a_long_internal_edge():
    """A caterpillar with one long internal edge above a cherry gives scaled
    lengths near 50, where the ratio in the divergence rounds to one."""
    table = TaxonTable()
    labels = [f"t{i}" for i in range(30)]
    text = labels[0] + ":0.1"
    for i, label in enumerate(labels[1:-2], start=1):
        text = f"({text},{label}:0.1):0.01"
    a = read_tree(f"({text},({labels[-2]}:0.1,{labels[-1]}:0.1):3.0);",
                  table, from_string=True)
    rng = np.random.default_rng(28)
    b = make_tree(random_topology(30, rng), rng, table)
    q = qr.sample(global_taxa(a), 2000, QUARTET_SALT)
    central = [qr.column(a, row)[1] for row in q]
    assert max(qr.scaled_lengths(central)) > 37.0
    d = qr.distance(a, b, q)
    assert math.isfinite(d)
    assert d == qr.distance(b, a, q)


def test_jsd_of_identical_distributions_is_zero():
    for x in (0.0, 1e-9, 0.5, 30.0):
        p = qr.distribution(1, x)
        assert qr.jsd_bits(p, p.copy()) == 0.0


# -- rate term ---------------------------------------------------------------

def test_rate_term():
    """rate_term has error 2u + 5u H^2 (forms script, section 3f).

    The definition form 1 - 2 sqrt(s1 s2)/(s1 + s2): the product (u), the
    sqrt (u, plus u/2 from the product), the sum (u) and the division (u)
    give the ratio a relative error of 3.5u on a value at most 1, and the
    subtraction adds u H^2.

    The sech form 1 - 1/cosh(ln(r)/2): r = s1/s2 (u) and log (u_f) give
    ln r an error u + u_f |ln r|, and dH^2/d(ln r) <= 1/4.  cosh (u_f) and
    the division (u) give sech an error (u_f + u) sech <= u_f + u.  The
    subtraction adds u H^2 <= u.
    """
    assert qr.rate_term(0.7, 0.7) == 0.0
    assert qr.rate_term(0.0, 0.0) == 0.0
    assert qr.rate_term(0.0, 2.0) == 1.0
    rng = np.random.default_rng(4)
    for _ in range(100):
        s1, s2 = (float(v) for v in rng.exponential(1.0, size=2))
        got = qr.rate_term(s1, s2)
        own = 2.0 * U64 + 5.0 * U64 * got
        h2 = 1.0 - 2.0 * math.sqrt(s1 * s2) / (s1 + s2)
        assert abs(got - h2) <= own + 3.5 * U64 + U64 * got
        assert got == qr.rate_term(s2, s1)
        r = s1 / s2
        h2_sech = 1.0 - 1.0 / math.cosh(math.log(r) / 2.0)
        sech_error = (U64 + U_F * abs(math.log(r))) / 4.0 + U_F + 2.0 * U64
        assert abs(got - h2_sech) <= own + sech_error


# -- the quartet sample ------------------------------------------------------

def test_mix64_is_the_splitmix64_of_the_package():
    for z in (0, 1, 2, 17, 2 ** 40 + 3, 2 ** 64 - 1, QUARTET_SALT):
        assert qr.mix64(z) == _splitmix64(z) == leaf_value(z)


def test_generator_matches_the_splitmix64_reference_output():
    """The first outputs of SplitMix64 from state 0, as published with the
    reference C code of Vigna's xoshiro generators."""
    gen = qr.SplitMix64(0)
    assert [gen.next() for _ in range(3)] == [
        0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_bounded_draw_rejects_the_top_of_the_range():
    # For m = 3, 2**64 // 3 * 3 = 2**64 - 1, so the word 2**64 - 1 is
    # rejected and the next word decides.
    words = iter([2 ** 64 - 1, 5])
    assert qr.bounded(lambda: next(words), 3) == 2
    words = iter([2 ** 64 - 2])
    assert qr.bounded(lambda: next(words), 3) == (2 ** 64 - 2) % 3


def test_seed_depends_on_the_taxon_set_only():
    taxa = [5, 900, 31, 77]
    assert qr.sample_seed(taxa, 9) == qr.sample_seed(sorted(taxa), 9)
    assert qr.sample_seed(taxa, 9) == qr.sample_seed(taxa + [31], 9)
    assert qr.sample_seed(taxa, 9) != qr.sample_seed(taxa, 10)
    acc = qr.mix64(9)
    for g in sorted(taxa):
        acc = (acc + qr.mix64(g)) % 2 ** 64
    assert qr.sample_seed(taxa, 9) == qr.mix64(acc)


def test_sample_is_identical_for_permuted_taxa():
    taxa = list(range(100, 140))
    rng = np.random.default_rng(0)
    shuffled = [int(v) for v in rng.permutation(taxa)]
    a = qr.sample(taxa, 500, QUARTET_SALT)
    b = qr.sample(shuffled + shuffled[:5], 500, QUARTET_SALT)
    assert np.array_equal(a, b)


def test_sample_rows_are_distinct_ascending_quartets_of_the_taxa():
    taxa = list(range(3, 200, 7))
    rows = qr.sample(taxa, 2000, QUARTET_SALT)
    assert rows.shape == (2000, 4) and rows.dtype == np.int64
    assert np.all(rows[:, 1:] > rows[:, :-1])
    assert set(rows.ravel().tolist()) <= set(taxa)
    assert len({tuple(r) for r in rows.tolist()}) == 2000


def test_sample_uses_every_quartet_when_the_taxa_give_at_most_n():
    taxa = [12, 3, 40, 7, 25, 9, 30, 18]           # C(8, 4) = 70
    expected = np.array(list(itertools.combinations(sorted(taxa), 4)))
    assert np.array_equal(qr.sample(taxa, 70, QUARTET_SALT), expected)
    assert np.array_equal(qr.sample(taxa, 500, QUARTET_SALT), expected)
    assert len(qr.sample(taxa, 69, QUARTET_SALT)) == 69


def test_sample_of_fewer_than_four_taxa_is_empty():
    rows = qr.sample([4, 8, 1], 100, QUARTET_SALT)
    assert rows.shape == (0, 4)


def test_a_smaller_sample_is_a_prefix_of_a_larger_one():
    taxa = list(range(30))                         # C(30, 4) = 27405
    small = qr.sample(taxa, 300, QUARTET_SALT)
    large = qr.sample(taxa, 3000, QUARTET_SALT)
    assert np.array_equal(small, large[:300])


def test_sample_is_pinned():
    """A regression pin of the sample contract.  The JavaScript port of the
    sample reproduces these rows."""
    rows = qr.sample(range(10, 60), 4, QUARTET_SALT)
    assert rows.tolist() == PINNED_ROWS


PINNED_ROWS = [[31, 36, 43, 44], [16, 28, 36, 47], [12, 13, 31, 51],
               [29, 48, 49, 53]]


# -- the distance ------------------------------------------------------------

def _forest(n_trees, n_taxa, seed, zero_fraction=0.1):
    rng = np.random.default_rng(seed)
    table = TaxonTable()
    trees = [make_tree(random_topology(n_taxa, rng), rng, table, zero_fraction)
             for _ in range(n_trees)]
    return trees, rng


def test_distance_from_a_tree_to_itself_is_zero():
    (tree,), rng = _forest(1, 30, 21)
    q = qr.sample(global_taxa(tree), 1000, QUARTET_SALT)
    assert qr.distance(tree, tree, q) == 0.0
    assert qr.distance(tree, copy.deepcopy(tree), q, rho=0.5) == 0.0


def test_doubling_every_edge_gives_distance_zero_exactly():
    """Doubling is exact in every operation: the edge lengths, the sums, the
    mean and the ratio c / cbar all scale by two without rounding."""
    (tree,), _ = _forest(1, 40, 22)
    q = qr.sample(global_taxa(tree), 2000, QUARTET_SALT)
    assert qr.distance(tree, scaled(tree, 2.0), q) == 0.0


def test_rescaling_by_two_and_a_half_is_within_the_rounding_bound():
    """Bound from the floating-point section (section 6) of
    docs/theory/algebra/lin1991divergence-higham2002accuracy-quartet-mean-
    length-sensitivity.py.

    The exact scaled lengths of T and 2.5 T are equal.  The computed scaled
    length of tree i has relative error at most delta_i, and to first order
    d^2 changes by at most (delta_1 + delta_2) G_max (section 6a), with
    G_max the maximum of G(x) = (x/3) e^-x (2 log2 3 + x / ln 2) (section 4).

    delta_1 = gamma_(N-1) + 2 gamma_(k-1) + 3u (section 6b): the sum of the N
    central lengths for cbar, the sum of the k edges of a central path, once
    in c_q and once through cbar, and the division by N, the division by cbar
    and the product with x*.  k is at most the edge count n_nodes - 1.
    delta_2 = delta_1 + 2u: each edge of 2.5 T is rounded once, which changes
    c_q and cbar by a relative u each.

    J and its gradient are zero where the two distributions are equal
    (endres2003metric-lin1991divergence-quartet-jsd.py, section 4), so the
    true change of d^2 is of second order and far below this first-order
    bound.  A distance check alone therefore cannot detect a relative scale
    error up to about 1e-6.  The test checks the scaled lengths directly: the
    computed x of T is x (1 + d1) and that of 2.5 T is x (1 + d2), with
    |d_i| <= delta_i, so |x1 - x2| <= (delta_1 + delta_2) x, and
    x <= min(x1, x2) / (1 - max(delta_1, delta_2)).
    """
    (tree,), _ = _forest(1, 40, 23)
    big = scaled(tree, 2.5)
    q = qr.sample(global_taxa(tree), 2000, QUARTET_SALT)
    n = len(q)
    k = tree.n_nodes - 1
    delta_1 = scale_error(n, k)
    delta_2 = delta_1 + 2.0 * U64
    x1 = qr.scaled_lengths([qr.column(tree, row)[1] for row in q])
    x2 = qr.scaled_lengths([qr.column(big, row)[1] for row in q])
    for a, b in zip(x1, x2):
        assert abs(a - b) <= (delta_1 + delta_2) * min(a, b) / (1.0 - delta_2)
    # A of the forms script, section 3, at d = 0: the evaluation of the
    # distributions and the divergences, and the scaled-length errors.
    bound = ((3.0 / math.log(2.0) + 14.0) * U64 + 6.0 * U_F
             + (delta_1 + delta_2) * G_MAX)
    d = qr.distance(tree, big, q)
    assert d * d <= bound


def test_metric_axioms_on_random_triples():
    """Non-negative, at most one, zero on the diagonal, symmetric bit for bit,
    and the triangle inequality.  Each computed distance can differ from the
    exact one by distance_error (forms script, section 3), so the inequality
    holds within the sum of the three errors."""
    trees, _ = _forest(6, 20, 24)
    q = qr.sample(global_taxa(trees[0]), 2000, QUARTET_SALT)
    n = len(q)
    edges = max(t.n_nodes for t in trees) - 1
    for rho in (QUARTET_RHO, 0.3, 1.0):
        D = np.array([[qr.distance(a, b, q, rho=rho) for b in trees] for a in trees])
        assert np.array_equal(D, D.T)
        assert np.array_equal(np.diag(D), np.zeros(len(trees)))
        assert D.min() >= 0.0 and D.max() <= 1.0
        err = np.array([[distance_error(float(d), n, edges, rho) for d in row]
                        for row in D])
        for i, j, k in itertools.permutations(range(len(trees)), 3):
            assert D[i, j] <= D[i, k] + D[k, j] + err[i, j] + err[i, k] + err[k, j]


def test_distance_goes_to_zero_through_an_interchange():
    """((P,Q),(R,S)) against ((P,R),(Q,S)), with central edge e.  As e goes to
    zero both trees go to the same tree, and the distance goes to zero.  The
    other internal edges keep cbar positive."""
    sub = {"P": "(a:0.1,b:0.2):0.05", "Q": "(c:0.15,d:0.1):0.07",
           "R": "(e:0.2,f:0.05):0.04", "S": "(g:0.1,h:0.12):0.06"}

    def tree(text, table):
        for key, value in sub.items():
            text = text.replace(key, value)
        return read_tree(text, table, from_string=True)

    def dist(e):
        table = TaxonTable()
        t1 = tree(f"((P,Q):{e!r},(R,S):0.0);", table)
        t2 = tree(f"((P,R):{e!r},(Q,S):0.0);", table)
        q = qr.sample(global_taxa(t1), 10_000, QUARTET_SALT)
        assert len(q) == 70
        return qr.distance(t1, t2, q)

    lengths = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
    values = [dist(e) for e in lengths]
    assert all(a > b for a, b in zip(values, values[1:]))
    # Near the star, JSD_q is quadratic in the scaled lengths (JSD derivation,
    # section 4), so d / e has a limit as e goes to zero.  The next term of
    # the expansion is of relative order e, so the change of d / e from one
    # length to the next falls with e.
    ratios = [d / e for d, e in zip(values, lengths)]
    steps = [abs(b - a) for a, b in zip(ratios, ratios[1:])]
    assert all(b < a for a, b in zip(steps, steps[1:]))
    # The two trees at e = 0 are one tree, but their columns can sum the same
    # edges in another order.  So the distance is zero within the rounding
    # bound at d = 0 (forms script, section 3), for 70 quartets.
    table = TaxonTable()
    k = tree("((P,Q):0.0,(R,S):0.0);", table).n_nodes - 1
    assert dist(0.0) <= distance_error(0.0, 70, k, QUARTET_RHO)


def test_star_tree_cases():
    """A star tree has cbar = 0, so every quartet is uniform.  Its distance to
    itself is zero, and its squared distance to a resolved tree lies in
    (0, kappa], with no division by zero."""
    table = TaxonTable()
    labels = [f"t{i}" for i in range(8)]
    star = read_tree("(" + ",".join(f"{x}:0.{i + 1}" for i, x in enumerate(labels))
                     + ");", table, from_string=True)
    q = qr.sample(global_taxa(star), 10_000, QUARTET_SALT)
    assert all(qr.column(star, row)[0] == -1 for row in q)
    assert qr.distance(star, star, q) == 0.0
    rng = np.random.default_rng(25)
    resolved = make_tree(random_topology(8, rng), rng, table)
    d = qr.distance(star, resolved, q)
    assert math.isfinite(d)
    k = resolved.n_nodes - 1
    assert 0.0 < d * d <= (KAPPA + KAPPA_ERROR
                           + squared_distance_error(KAPPA, len(q), k, QUARTET_RHO))
    assert math.isfinite(qr.distance(star, resolved, q, rho=0.5))


def test_rate_mixture():
    """T against 2 T: the shape term is exactly zero, and s2 = 2 s1 exactly,
    so both sides evaluate H^2 of the same ratio.  Each evaluation of
    rate_term has error 2u + 5u H^2 (forms script, section 3f).  The products
    with rho add u rho H^2 on each side.  So d^2 differs by at most
    rho (2 (2u + 5u H^2) + 2u H^2), d by that over 2d, and the two square
    roots add u d each."""
    (tree,), _ = _forest(1, 20, 26)
    q = qr.sample(global_taxa(tree), 1000, QUARTET_SALT)
    double = scaled(tree, 2.0)
    h2 = qr.rate_term(1.0, 2.0)
    for rho in (1.0, 0.25):
        expected = math.sqrt(rho * h2)
        dd2 = rho * (2.0 * (2.0 * U64 + 5.0 * U64 * h2) + 2.0 * U64 * h2)
        bound = dd2 / (2.0 * expected) + 2.0 * U64 * expected
        assert abs(qr.distance(tree, double, q, rho=rho) - expected) <= bound


def test_distance_refuses_an_empty_sample():
    (tree,), _ = _forest(1, 10, 27)
    with pytest.raises(ValueError):
        qr.distance(tree, tree, np.empty((0, 4), dtype=np.int64))
