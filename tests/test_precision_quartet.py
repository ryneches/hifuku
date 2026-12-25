"""The rounding bound of the quartet distance holds, and is not vacuous.

The bound is derived in
docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py
and implemented by :func:`hifuku.precision.quartet_squared_distance_error`,
:func:`hifuku.precision.quartet_distance_error` and
:func:`hifuku.precision.quartet_lambda_error`.  The tests check it in two ways:

- The float64 reference (``hifuku.metric.quartet_reference``) against an exact
  evaluation: exact central and pendant lengths from the Euler-tour oracle of
  ``tests/quartet_oracle.py``, exact scaled lengths in fractions, and the
  divergences in mpmath at 40 digits.
- A float32 emulation of a device against the float64 reference.  The
  emulation holds the edge lengths in float32, adds each column in float32,
  reduces the N totals and the N divergences as a device does (a chain per
  thread, then a tree of the partial sums), and evaluates exp, log, division
  and sqrt in float32.  One emulation rounds each function result once.  The
  other also moves each function result by nearly the full error that the
  WGSL specification allows, with a fixed or a random sign.

A bound of this kind usually exceeds the actual difference by orders of
magnitude.  The tests do not tighten the bound to the observed difference.

Ref: higham2002accuracy (Lemma 3.1; eqs. (3.4) and (3.5)).
Ref: w3c2026wgsl (section 15.7.4.1, the accuracy of f32 functions).
"""
from __future__ import annotations

import copy
import math
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest

from hifuku.anchor_triangle import (AnchorTriangle, barycentric_from_squared,
                                    embed_anchor_triangle)
from hifuku.constants import QUARTET_SALT
from hifuku.metric import quartet_reference as qr
from hifuku.precision import (ARITHMETIC_ERROR, UNIT_ROUNDOFF, quartet_distance_error,
                              quartet_lambda_error,
                              quartet_reduction_depth, quartet_squared_distance_error)
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree
from tests.quartet_oracle import QuartetOracle

F32 = np.float32
THREADS = 256           # the threads of the emulated device reduction


# -- trees ---------------------------------------------------------------------

def _random_topology(n, rng):
    nodes = [f"t{i}" for i in range(n)]
    while len(nodes) > 2:
        i, j = sorted(rng.choice(len(nodes), size=2, replace=False))
        b = nodes.pop(j)
        a = nodes.pop(i)
        nodes.append((a, b))
    return (nodes[0], nodes[1])


def _newick(t, lengths):
    def walk(x):
        body = f"({walk(x[0])},{walk(x[1])})" if isinstance(x, tuple) else x
        return f"{body}:{next(lengths)!r}"
    return f"({walk(t[0])},{walk(t[1])});"


def random_tree(n, rng, table, mean=0.1):
    def lengths():
        while True:
            yield float(rng.exponential(mean))
    return read_tree(_newick(_random_topology(n, rng), lengths()), table,
                     from_string=True)


def shrink_internal_edges(tree, factor):
    """A copy of the tree with every internal edge times ``factor``."""
    out = copy.deepcopy(tree)
    for v in range(tree.n_leaves, tree.n_nodes):
        if v != tree.root:
            out.edge_len[v] = tree.edge_len[v] * factor
    return out


def global_taxa(tree):
    return sorted(int(v) for v in tree.global_leaf_indices[:tree.n_leaves])


def path_edges(*trees):
    """An upper bound on the edges that one central or pendant length sums."""
    return max(t.n_nodes for t in trees) - 1


# -- the float64 reference, step by step ----------------------------------------

def reference_squared(tree1, tree2, quartets, k, rho):
    """d^2 as qr.distance forms it, in the same order of operations."""
    parts = []
    for tree in (tree1, tree2):
        cols = [qr.column(tree, row) for row in quartets]
        central = [c[1] for c in cols]
        pendant = [c[2] for c in cols]
        parts.append(([c[0] for c in cols], qr.scaled_lengths(central, pendant, k),
                      qr._mean_total_length(central, pendant)))
    (top1, x1, s1), (top2, x2, s2) = parts
    shape = 0.0
    for q in range(len(quartets)):
        shape += qr.jsd_bits(qr.distribution(top1[q], x1[q]),
                             qr.distribution(top2[q], x2[q]))
    shape /= len(quartets)
    return (1.0 - rho) * shape + rho * qr.rate_term(s1, s2), parts


# -- the exact evaluation -------------------------------------------------------

def exact_squared(tree1, tree2, quartets, k, rho):
    """d^2 from exact columns, exact scaled lengths and 40-digit logs."""
    mp.mp.dps = 40
    n = len(quartets)

    def side(tree):
        oracle = QuartetOracle(tree)
        cols = [oracle.column(row) for row in quartets]
        s = sum(c + p for _, c, p in cols) / n
        xs = [Fraction(k) * c / s if s != 0 else Fraction(0) for _, c, _ in cols]
        return [c[0] for c in cols], xs, s

    def dist(t, xq):
        if t == -1:
            return [mp.mpf(1) / 3] * 3
        off = mp.exp(-mp.mpf(xq.numerator) / xq.denominator) / 3
        out = [off] * 3
        out[t] = 1 - 2 * off
        return out

    (t1, x1, s1), (t2, x2, s2) = side(tree1), side(tree2)
    shape = mp.mpf(0)
    for q in range(n):
        p, r = dist(t1[q], x1[q]), dist(t2[q], x2[q])
        for a, b in zip(p, r):
            m = a + b
            if a > 0:
                shape += a * mp.log(2 * a / m)
            if b > 0:
                shape += b * mp.log(2 * b / m)
    shape /= 2 * mp.log(2) * n
    S1 = mp.mpf(s1.numerator) / s1.denominator
    S2 = mp.mpf(s2.numerator) / s2.denominator
    rate = (mp.sqrt(S1) - mp.sqrt(S2)) ** 2 / (S1 + S2) if S1 + S2 > 0 else mp.mpf(0)
    rho_q = mp.mpf(Fraction(rho).numerator) / Fraction(rho).denominator
    return (1 - rho_q) * shape + rho_q * rate


# -- the float32 device emulation -----------------------------------------------

def _postorder(tree):
    out, stack = [], [(int(tree.root), False)]
    while stack:
        v, done = stack.pop()
        if v < tree.n_leaves:
            continue
        if done:
            out.append(v)
        else:
            stack += [(v, True), (int(tree.right_child[v]), False),
                      (int(tree.left_child[v]), False)]
    return out


_POPCOUNT = np.array([bin(i).count("1") for i in range(16)])
_CODE = np.full(16, -1)
for _value, _code in qr._TOPOLOGY_OF_PAIR.items():
    _CODE[_value] = _code


def device_columns(tree, quartets):
    """(topology, c, p): the columns, with each sum formed in float32 from the
    float32 edge lengths, in node order."""
    n = len(quartets)
    leaf_of = {int(tree.global_leaf_indices[i]): i for i in range(tree.n_leaves)}
    value = np.zeros((n, tree.n_nodes), dtype=np.int64)
    rows = np.arange(n)
    for j in range(4):
        value[rows, [leaf_of[int(g)] for g in quartets[:, j]]] |= 1 << j
    for v in _postorder(tree):
        value[:, v] = value[:, int(tree.left_child[v])] | value[:, int(tree.right_child[v])]
    count = _POPCOUNT[value]
    edges = tree.edge_len.astype(F32)
    central = np.zeros(n, dtype=F32)
    pendant = np.zeros(n, dtype=F32)
    topology = np.full(n, -1)
    for v in range(tree.n_nodes):
        if v == tree.root:
            continue
        is_central = count[:, v] == 2
        central = central + np.where(is_central, edges[v], F32(0))
        pendant = pendant + np.where((count[:, v] == 1) | (count[:, v] == 3),
                                     edges[v], F32(0))
        topology = np.where(is_central, _CODE[value[:, v]], topology)
    topology = np.where(central == 0, -1, topology)
    return topology, central, pendant


def device_sum(terms):
    """A float32 reduction: a chain of terms t, t + T, ... in each of T
    threads, then a tree of the T partial sums.  Returns (sum, depth)."""
    terms = np.asarray(terms, dtype=F32)
    n = len(terms)
    threads = min(THREADS, 1 << (n.bit_length() - 1))
    partial = terms[:threads].copy()
    for start in range(threads, n, threads):
        block = terms[start:start + threads]
        partial[:len(block)] = partial[:len(block)] + block
    while len(partial) > 1:
        partial = partial[0::2] + partial[1::2]
    depth = -(-n // threads) - 1 + (threads.bit_length() - 1)
    return F32(partial[0]), depth


class Device:
    """The float32 functions of an emulated device.

    ``sign`` None rounds each result once.  Otherwise each result is first
    moved by nearly the full error that ARITHMETIC_ERROR["float32"] allows,
    in the direction ``sign`` (+1 or -1), or in a random direction when
    ``sign`` is "random".  The margin of 2u leaves room for the final
    rounding to float32.
    """

    def __init__(self, sign=None, seed=0):
        self.sign = sign
        self.rng = np.random.default_rng(seed)
        self.e = ARITHMETIC_ERROR["float32"]
        self.u = UNIT_ROUNDOFF["float32"]

    def _direction(self, shape):
        if self.sign is None:
            return np.zeros(shape)
        if self.sign == "random":
            return self.rng.choice([-1.0, 1.0], size=shape)
        return np.full(shape, float(self.sign))

    def _relative(self, exact, figure):
        exact = np.asarray(exact, dtype=np.float64)
        move = self._direction(exact.shape) * np.maximum(figure - 2 * self.u, 0.0)
        return (exact * (1.0 + move)).astype(F32)

    def div(self, a, b):
        return self._relative(np.asarray(a, np.float64) / np.asarray(b, np.float64),
                              self.e["division"])

    def sqrt(self, a):
        return self._relative(np.sqrt(np.asarray(a, np.float64)), self.e["sqrt"])

    def exp_neg(self, x):
        x = np.asarray(x, np.float64)
        return self._relative(np.exp(-x), self.e["exp"][0] + self.e["exp"][1] * x)

    def log(self, y):
        y = np.asarray(y, np.float64)
        exact = np.log(y)
        a_l, r_l = self.e["log"]
        inside = (y >= 0.5) & (y <= 2.0)
        move = np.where(inside, np.maximum(a_l - 2 * self.u * np.abs(exact), 0.0),
                        np.maximum(r_l - 2 * self.u, 0.0) * np.abs(exact))
        return (exact + self._direction(exact.shape) * move).astype(F32)


def device_distributions(device, topology, x):
    off = device.div(device.exp_neg(x), F32(3.0))
    main = F32(1.0) - F32(2.0) * off
    n = len(x)
    out = np.empty((n, 3), dtype=F32)
    for k in range(3):
        out[:, k] = np.where(topology == k, main, off)
    out[topology == -1] = F32(1.0 / 3.0)
    return out


def device_jsd(device, p, q):
    total = None
    for k in range(3):
        a, b = p[:, k], q[:, k]
        m = a + b
        safe = np.where(m > 0, m, F32(1.0))
        # A term of weight zero adds zero; its log argument is set to one so
        # that the unused branch of np.where stays finite.
        ya = np.where(a > 0, device.div(F32(2.0) * a, safe), F32(1.0))
        yb = np.where(b > 0, device.div(F32(2.0) * b, safe), F32(1.0))
        ta = np.where(a > 0, a * device.log(ya), F32(0))
        tb = np.where(b > 0, b * device.log(yb), F32(0))
        term = (ta + tb).astype(F32)
        total = term if total is None else (total + term).astype(F32)
    return np.maximum(total * F32(1.0 / (2.0 * math.log(2.0))), F32(0))


def device_squared(device, walker, anchor, quartets, k, rho):
    """d^2 between a walker, read on the device, and an anchor, whose scaled
    lengths and mean length come from the float64 reference.  Returns
    (d^2 as a float32, reduction depth)."""
    n = len(quartets)
    top_w, c, p = device_columns(walker, quartets)
    s_sum, depth = device_sum((c + p).astype(F32))
    s_w = device.div(s_sum, F32(n))
    x_w = F32(k) * device.div(c, s_w)
    cols = [qr.column(anchor, row) for row in quartets]
    top_a = np.array([col[0] for col in cols])
    central = [col[1] for col in cols]
    pendant = [col[2] for col in cols]
    x_a = qr.scaled_lengths(central, pendant, k).astype(F32)
    s_a = F32(qr._mean_total_length(central, pendant))
    jsd = device_jsd(device, device_distributions(device, top_w, x_w),
                     device_distributions(device, top_a, x_a))
    j_sum, _ = device_sum(jsd)
    shape = device.div(j_sum, F32(n))
    diff = device.sqrt(s_w) - device.sqrt(s_a)
    rate = np.minimum(device.div(diff * diff, s_w + s_a), F32(1.0))
    r = F32(rho)
    return F32((F32(1.0) - r) * shape + r * rate), depth


# -- cases ------------------------------------------------------------------

def _cases():
    """(name, tree1, tree2, quartets, k, rho): ordinary, large-x, near-star and
    star cases on random trees."""
    rng = np.random.default_rng(61)
    table = TaxonTable()
    a = random_tree(24, rng, table)
    b = random_tree(24, rng, table)
    q = qr.sample(global_taxa(a), 1500, QUARTET_SALT)
    star = shrink_internal_edges(a, 0.0)
    out = [("ordinary", a, b, q, 10.0, 0.0),
           ("ordinary rate", a, b, q, 10.0, 0.3),
           ("rate only", a, b, q, 10.0, 1.0),
           ("x up to hundreds", a, b, q, 400.0, 0.0),
           ("x past exp underflow", a, b, q, 5000.0, 0.2),
           ("near star", shrink_internal_edges(a, 1e-6), b, q, 10.0, 0.0),
           ("near star to star", shrink_internal_edges(a, 1e-6), star, q, 10.0, 0.0),
           ("star", star, b, q, 10.0, 0.3)]
    return out


CASES = _cases()


# -- float64 reference against exact --------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_the_float64_reference_is_within_the_bound_of_the_exact_distance(case):
    _name, t1, t2, q, k, rho = case
    n, edges = len(q), path_edges(t1, t2)
    squared, _parts = reference_squared(t1, t2, q, k, rho)
    d = qr.distance(t1, t2, q, k, rho=rho)
    assert d == math.sqrt(squared)
    exact2 = exact_squared(t1, t2, q, k, rho)
    bound2 = quartet_squared_distance_error(n, "float64", squared, edges, rho)
    assert abs(mp.mpf(squared) - exact2) <= bound2
    bound = quartet_distance_error(n, "float64", d, edges, rho)
    assert abs(mp.mpf(d) - mp.sqrt(exact2)) <= bound


def test_the_large_x_case_reaches_the_underflow_of_exp():
    _name, t1, _t2, q, k, _rho = CASES[4]
    cols = [qr.column(t1, row) for row in q]
    x = qr.scaled_lengths([c[1] for c in cols], [c[2] for c in cols], k)
    assert max(x) > 745.0
    assert math.exp(-max(x)) == 0.0


# -- float32 emulation against the float64 reference ---------------------------

DEVICES = {"rounded": Device(), "upper": Device(+1), "lower": Device(-1),
           "random": Device("random", seed=5)}


@pytest.mark.parametrize("device", DEVICES, ids=list(DEVICES))
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_a_float32_device_is_within_the_bound_of_the_reference(case, device):
    _name, walker, anchor, q, k, rho = case
    n, edges = len(q), path_edges(walker, anchor)
    d2_64, _parts = reference_squared(walker, anchor, q, k, rho)
    d2_32, depth = device_squared(DEVICES[device], walker, anchor, q, k, rho)
    bound2 = (quartet_squared_distance_error(n, "float32", float(d2_32), edges, rho,
                                             sum_depth=depth)
              + quartet_squared_distance_error(n, "float64", d2_64, edges, rho))
    assert abs(float(d2_32) - d2_64) <= bound2
    d_32 = float(DEVICES[device].sqrt(d2_32))
    d_64 = math.sqrt(d2_64)
    bound = (quartet_distance_error(n, "float32", d_32, edges, rho, sum_depth=depth)
             + quartet_distance_error(n, "float64", d_64, edges, rho))
    assert abs(d_32 - d_64) <= bound


def test_a_float32_device_on_the_full_sample_is_within_the_bound():
    """N = 16384 on 40 taxa, which give more quartets than the sample holds."""
    rng = np.random.default_rng(62)
    table = TaxonTable()
    walker, anchor = random_tree(40, rng, table), random_tree(40, rng, table)
    q = qr.sample(global_taxa(walker))
    assert len(q) == 16384
    edges = path_edges(walker, anchor)
    k = qr.scale_constant([anchor], n=2000)
    d2_64, _ = reference_squared(walker, anchor, q, k, 0.0)
    for device in DEVICES.values():
        d2_32, depth = device_squared(device, walker, anchor, q, k, 0.0)
        assert depth == 16384 // THREADS - 1 + 8
        bound = (quartet_squared_distance_error(len(q), "float32", float(d2_32),
                                                edges, 0.0, sum_depth=depth)
                 + quartet_squared_distance_error(len(q), "float64", d2_64, edges, 0.0))
        assert abs(float(d2_32) - d2_64) <= bound


def test_the_bound_detects_a_device_with_a_wrong_scale_constant():
    """A device that holds k with a relative error of 1e-3, far above the
    float32 rounding of k, moves d^2 by more than the bound on the ordinary
    case.  So the bound separates such an error from rounding."""
    _name, walker, anchor, q, k, rho = CASES[0]
    n, edges = len(q), path_edges(walker, anchor)
    d2_64, _ = reference_squared(walker, anchor, q, k, rho)
    d2_32, depth = device_squared(Device(), walker, anchor, q, k * (1.0 + 1e-3), rho)
    bound = (quartet_squared_distance_error(n, "float32", float(d2_32), edges, rho,
                                            sum_depth=depth)
             + quartet_squared_distance_error(n, "float64", d2_64, edges, rho))
    assert abs(float(d2_32) - d2_64) > bound


# -- chart position -------------------------------------------------------------

def test_a_float32_chart_position_is_within_the_bound():
    """Three anchors and a walker on 30 taxa.  The triangle comes from the
    anchors' float64 distances.  Both readings place the walker with the
    float64 closed form, as the CUDA engine does."""
    rng = np.random.default_rng(63)
    table = TaxonTable()
    anchors = [random_tree(30, rng, table) for _ in range(3)]
    q = qr.sample(global_taxa(anchors[0]), 3000, QUARTET_SALT)
    k = qr.scale_constant(anchors, n=3000)
    edges = path_edges(*anchors)
    d = {(i, j): qr.distance(anchors[i], anchors[j], q, k)
         for i in range(3) for j in range(3) if i < j}
    P1, P2, P3 = embed_anchor_triangle(d[0, 1], d[0, 2], d[1, 2])
    dist = np.array([[0, d[0, 1], d[0, 2]], [d[0, 1], 0, d[1, 2]],
                     [d[0, 2], d[1, 2], 0]])
    triangle = AnchorTriangle(P1, P2, P3, None, None, None, dist, np.ones((3, 3)))
    for seed in range(4):
        walker = random_tree(30, np.random.default_rng(100 + seed), table)
        edges_w = max(edges, path_edges(walker))
        s64 = [reference_squared(walker, a, q, k, 0.0)[0] for a in anchors]
        lam64, _ = barycentric_from_squared(*s64, triangle)
        for device in DEVICES.values():
            readings = [device_squared(device, walker, a, q, k, 0.0) for a in anchors]
            depth = readings[0][1]
            lam32, _ = barycentric_from_squared(*(float(r[0]) for r in readings),
                                                triangle)
            bound = (quartet_lambda_error(s64, triangle, len(q), "float32", edges_w,
                                          sum_depth=depth)
                     + quartet_lambda_error(s64, triangle, len(q), "float64", edges_w))
            assert np.all(np.abs(lam32[:2] - lam64[:2]) <= bound)


# -- the bound itself ------------------------------------------------------------

def test_the_bound_needs_no_case_at_distance_zero():
    """At d = 0 the step from d^2 to d is sqrt of the d^2 bound."""
    squared = quartet_squared_distance_error(1000, "float64", 0.0, 50)
    assert quartet_distance_error(1000, "float64", 0.0, 50) == pytest.approx(
        math.sqrt(squared), rel=1e-12)


def test_the_bound_grows_with_the_sample_and_the_reduction_depth():
    small = quartet_squared_distance_error(1000, "float32", 0.1, 50, sum_depth=999)
    large = quartet_squared_distance_error(16384, "float32", 0.1, 50, sum_depth=16383)
    shallow = quartet_squared_distance_error(16384, "float32", 0.1, 50, sum_depth=71)
    assert small < large
    assert shallow < large
    assert (quartet_squared_distance_error(16384, "float64", 0.1, 50)
            < quartet_squared_distance_error(16384, "float32", 0.1, 50, sum_depth=71))


def test_the_bound_is_not_vacuous_at_the_full_sample():
    """At N = 16384, a squared distance of 0.1 and 120 edges.  These limits
    are not tolerances: they check that the bound can separate a rounding
    difference from a disagreement."""
    n = 16384
    assert quartet_squared_distance_error(n, "float64", 0.1, 120) < 1e-11
    assert quartet_squared_distance_error(n, "float32", 0.1, 120, sum_depth=71) < 1e-4
    assert quartet_squared_distance_error(n, "float32", 0.1, 120, threads=256) < 1e-4


def test_a_float32_bound_needs_the_device_reduction():
    """At float32 the reduction depth sets most of the bound, so the call
    must give it, or the thread count from which it follows."""
    with pytest.raises(ValueError, match="sum_depth or threads"):
        quartet_squared_distance_error(16384, "float32", 0.1, 120)
    with pytest.raises(ValueError, match="sum_depth or threads"):
        quartet_distance_error(16384, "float32", 0.3, 120)
    with pytest.raises(ValueError, match="not both"):
        quartet_squared_distance_error(16384, "float32", 0.1, 120, sum_depth=71,
                                       threads=256)


@pytest.mark.parametrize("n", [16384, 3000, 1500, 1000, 256])
def test_the_depth_from_the_thread_count_is_that_of_the_emulated_device(n):
    _sum, depth = device_sum(np.ones(n, dtype=F32))
    assert quartet_reduction_depth(n, THREADS) == depth
    assert (quartet_squared_distance_error(n, "float32", 0.1, 50, threads=THREADS)
            == quartet_squared_distance_error(n, "float32", 0.1, 50, sum_depth=depth))


@pytest.mark.parametrize("n", [70, 5])
def test_the_depth_covers_a_sample_smaller_than_the_thread_count(n):
    """The emulation uses fewer threads when N is below THREADS.  A device
    with THREADS threads adds zeros in its tree, so its depth is larger."""
    _sum, depth = device_sum(np.ones(n, dtype=F32))
    assert quartet_reduction_depth(n, THREADS) >= depth


def test_the_bound_refuses_a_precision_it_does_not_cover():
    with pytest.raises(ValueError, match="float-float"):
        quartet_squared_distance_error(100, "float-float", 0.1, 10)
    with pytest.raises(ValueError, match="unrecorded"):
        quartet_squared_distance_error(100, "", 0.1, 10)
    with pytest.raises(ValueError, match="records"):
        quartet_squared_distance_error(100, "float16", 0.1, 10)
    with pytest.raises(ValueError, match="k u reaches 1"):
        quartet_squared_distance_error(10 ** 9, "float32", 0.1, 10, threads=1)
