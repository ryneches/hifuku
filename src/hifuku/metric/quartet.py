"""The quartet Jensen-Shannon distance as parallel numba kernels.

This module computes the distance of :mod:`hifuku.metric.quartet_reference`
with compiled kernels that run in parallel over the quartets of the sample.
The reference is the oracle of this module, and this module is the oracle of
the device kernels.  For two trees on a fixed sample Q of N quartets,

    d^2 = (1 - rho) d_shape^2 + rho H^2,
    d_shape^2 = (1/N) sum_{q in Q} JSD(pi_1(q), pi_2(q)).

The steps are those of the reference:

1. :func:`quartet_columns` reads the topology, the central length c_q and the
   pendant length p_q of each quartet from a tree.
2. :func:`scaled_lengths` gives x_q = k (c_q / s), with s the mean total
   quartet length c_q + p_q over the sample and k the scale constant of the
   framework.
3. Each quartet gets the distribution f(x) = 1 - (2/3) e^-x on the type of
   the tree and e^-x / 3 on each other type (:func:`tree_distributions`).
4. The Jensen-Shannon divergence in bits of each quartet, and its mean over
   the sample, give d_shape^2.
5. The rate term H^2 compares the mean total quartet lengths of the trees.

The quality of a pair is 1 - d_shape^2 / E0, clipped to [0, 1].  E0 is the
plug-in baseline of docs/theory/algebra/
endres2003metric-lin1991divergence-quartet-quality-baseline.py: the mean of
B(x1_q, x2_q') over every pair of quartets of the sample, with B the expected
divergence of one quartet for unrelated types (:func:`unrelated_baseline`).
A pair passes the quality floor of :func:`quality_floor` when its quality is
above it.  The floor comes from the variance of d_shape^2 under a random
relabeling of the taxa (docs/theory/algebra/
hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py).

The sums over the sample are serial and in sample order, as in the
reference, so a result does not depend on the thread count.

Ref: estabrook1985comparison (quartets and their inherited subtrees, p. 196).
Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence in bits).
Ref: endres2003metric (Definition 1, the function L; the metric property).
"""
from __future__ import annotations

import dataclasses
import functools
import math
from typing import NamedTuple

import numba
import numpy as np
from numba import njit, prange

from hifuku.constants import (QUARTET_FLOOR_BINS, QUARTET_MIN_TAXA, QUARTET_N,
                              QUARTET_QUALITY_DELTA, QUARTET_RHO, QUARTET_SALT,
                              QUARTET_SERIAL_MAX_QUARTETS)
from hifuku.precision.metric import QUARTET_X_STAR
from hifuku.metric import quartet_reference as _reference

#: The topology code of each 4-bit value with two bits set, as in the
#: reference.  Bit j stands for the quartet's taxon j in ascending order of
#: global index.  A pair and its complement name the same split.
_TOPOLOGY_OF_PAIR = np.full(16, -1, dtype=np.int8)
for _mask, _code in ((0b0011, 0), (0b1100, 0), (0b0101, 1), (0b1010, 1),
                     (0b1001, 2), (0b0110, 2)):
    _TOPOLOGY_OF_PAIR[_mask] = _code

#: The number of bits set in each 4-bit value.
_POPCOUNT4 = np.array([bin(v).count("1") for v in range(16)], dtype=np.int8)

_TWO_LN2 = 2.0 * math.log(2.0)


# -- the quartet columns -----------------------------------------------------

@njit(cache=True, parallel=True)
def _columns_kernel(parent, edge_len, root, leaves, n_chunks, popcount4,
                    topology_of_pair, topology_out, central_out, pendant_out):
    """Read the columns of a block of quartets in each parallel chunk.

    For each of the four leaves of a quartet, the kernel climbs the parent
    pointers to the root and sets the leaf's bit in each node below the
    root.  Each node then holds the bitwise OR of the bits of the leaves
    below it.  This is the value of the postorder pass of the reference, and
    the nodes that the climbs do not reach hold zero.  The kernel then reads
    each reached node and clears it for the next quartet.
    """
    n_nodes = parent.shape[0]
    n = leaves.shape[0]
    chunk = (n + n_chunks - 1) // n_chunks
    for ci in prange(n_chunks):
        mask = np.zeros(n_nodes, dtype=np.uint8)
        reached = np.empty(n_nodes, dtype=np.int32)
        first = ci * chunk
        last = min(first + chunk, n)
        for q in range(first, last):
            n_reached = 0
            for j in range(4):
                bit = np.uint8(1 << j)
                v = leaves[q, j]
                while v != root:
                    if mask[v] == 0:
                        reached[n_reached] = v
                        n_reached += 1
                    mask[v] |= bit
                    v = parent[v]
            topology = -1
            central = 0.0
            pendant = 0.0
            for i in range(n_reached):
                v = reached[i]
                value = mask[v]
                bits = popcount4[value]
                if bits == 2:
                    central += edge_len[v]
                    topology = topology_of_pair[value]
                elif bits == 1 or bits == 3:
                    pendant += edge_len[v]
                mask[v] = 0
            if central == 0.0:
                topology = -1
            topology_out[q] = topology
            central_out[q] = central
            pendant_out[q] = pendant


def _leaf_nodes(tree, quartets: np.ndarray) -> np.ndarray:
    """Return the leaf node of each global taxon index of the quartets.

    Raises
    ------
    ValueError
        If the tree does not hold a taxon of the quartets.
    """
    g = np.asarray(tree.global_leaf_indices[:tree.n_leaves], dtype=np.int64)
    size = int(max(g.max(), quartets.max())) + 1
    node_of = np.full(size, -1, dtype=np.int32)
    node_of[g] = np.arange(tree.n_leaves, dtype=np.int32)
    leaves = node_of[quartets]
    if np.any(leaves < 0):
        missing = sorted(set(quartets[leaves < 0].tolist()))
        raise ValueError(f"the tree does not hold global taxa {missing[:10]}")
    return leaves


def quartet_columns(tree, quartets) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the quartet tree of each quartet of a sample from a tree.

    The result is the result of :func:`quartet_reference.column` for each
    row.  The function climbs from the four leaves of each quartet to the
    root, so a quartet costs time in proportion to the depth of its leaves,
    not to the size of the tree.  The quartets run in parallel.  Each length
    is a sum of edge lengths in an order that can differ from the order of
    the reference.

    Parameters
    ----------
    tree : HifukuTree
        A tree with ``global_leaf_indices`` set.  A zero-length edge stands
        for a polytomy.
    quartets : array_like of int
        Shape (N, 4).  Each row holds four distinct global taxon indices in
        ascending order.

    Returns
    -------
    topology : np.ndarray
        int8, shape (N,).  0 for ab|cd, 1 for ac|bd, 2 for ad|bc, and -1
        when the central length is zero.
    central : np.ndarray
        float64, shape (N,).  The sum of the lengths of the central edges.
    pendant : np.ndarray
        float64, shape (N,).  The sum of the lengths of the pendant edges.

    Raises
    ------
    ValueError
        If the quartets do not have shape (N, 4), if a row is not ascending,
        or if the tree does not hold a taxon of the quartets.
    """
    q = np.ascontiguousarray(quartets, dtype=np.int64)
    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError(f"the quartets must have shape (N, 4), not {q.shape}")
    n = q.shape[0]
    topology = np.empty(n, dtype=np.int8)
    central = np.empty(n, dtype=np.float64)
    pendant = np.empty(n, dtype=np.float64)
    if n == 0:
        return topology, central, pendant
    if np.any(q[:, 1:] <= q[:, :-1]):
        raise ValueError("each quartet must hold four ascending global indices")
    leaves = _leaf_nodes(tree, q)
    n_chunks = max(1, min(numba.get_num_threads(), n))
    _columns_kernel(np.ascontiguousarray(tree.parent, dtype=np.int32),
                    np.ascontiguousarray(tree.edge_len, dtype=np.float64),
                    int(tree.root), leaves, n_chunks, _POPCOUNT4,
                    _TOPOLOGY_OF_PAIR, topology, central, pendant)
    return topology, central, pendant


# -- the scale and the distributions --------------------------------------------

@njit(cache=True)
def _mean_total_length(central, pendant):
    """Return s = (1/N) sum_q (c_q + p_q), with the sum in sample order."""
    total = 0.0
    for q in range(central.shape[0]):
        total += central[q] + pendant[q]
    return total / central.shape[0]


@njit(cache=True)
def _scaled_lengths(central, pendant, k):
    """Return x_q = k (c_q / s), or zeros when s = 0."""
    s = _mean_total_length(central, pendant)
    out = np.zeros(central.shape[0], dtype=np.float64)
    if s == 0.0:
        return out
    for q in range(central.shape[0]):
        out[q] = k * (central[q] / s)
    return out


def scaled_lengths(central, pendant, k: float) -> np.ndarray:
    """Return the scaled length x_q = k (c_q / s) of each quartet.

    s is the mean total quartet length over the sample.  The function adds
    c_q + p_q in sample order, divides the sum by N, divides each c_q by s,
    and multiplies the ratio by k, as :func:`quartet_reference.scaled_lengths`
    does.  When s = 0, every x_q is 0, which gives the uniform distribution.

    Parameters
    ----------
    central, pendant : array_like of float
        The central and pendant lengths of the quartets, N >= 1 values each.
    k : float
        The scale constant of the framework.

    Returns
    -------
    np.ndarray
        float64, shape (N,).
    """
    c = np.ascontiguousarray(central, dtype=np.float64)
    p = np.ascontiguousarray(pendant, dtype=np.float64)
    if c.shape != p.shape or c.ndim != 1 or c.shape[0] == 0:
        raise ValueError("central and pendant must be two vectors of one "
                         "length N >= 1")
    return _scaled_lengths(c, p, float(k))


@njit(cache=True, parallel=True)
def _distributions_kernel(topology, x, out):
    for q in prange(x.shape[0]):
        t = topology[q]
        if t < 0:
            out[q, 0] = 1.0 / 3.0
            out[q, 1] = 1.0 / 3.0
            out[q, 2] = 1.0 / 3.0
        else:
            other = math.exp(-x[q]) / 3.0
            out[q, 0] = other
            out[q, 1] = other
            out[q, 2] = other
            out[q, t] = 1.0 - 2.0 * other


def tree_distributions(topology, central, pendant, k: float) -> np.ndarray:
    """Return the distribution of each quartet of a tree over its three types.

    The function scales the central lengths with :func:`scaled_lengths`.
    The type of the tree gets f(x) = 1 - (2/3) e^-x, which the function
    computes as 1 - 2 (e^-x / 3).  Each other type gets e^-x / 3.  An
    unresolved quartet (topology -1) gets 1/3 for each type.

    Parameters
    ----------
    topology : array_like of int
        The topology codes from :func:`quartet_columns`.
    central, pendant : array_like of float
        The central and pendant lengths from :func:`quartet_columns`.
    k : float
        The scale constant of the framework.

    Returns
    -------
    np.ndarray
        float64, shape (N, 3).  Entry [q, t] is the probability of type t.
    """
    x = scaled_lengths(central, pendant, k)
    t = np.ascontiguousarray(topology, dtype=np.int8)
    out = np.empty((x.shape[0], 3), dtype=np.float64)
    _distributions_kernel(t, x, out)
    return out


# -- the divergence ---------------------------------------------------------------

@njit(cache=True, inline="always")
def _divergence_term(a, e, s):
    """Return a ln(2a / s) from e = (2a - s) / s, as the reference does."""
    if a == 0.0:
        return 0.0
    if e == -1.0:
        return a * math.log(2.0 * a / s)
    # When a equals the other probability, e is exactly 0 and log1p(0) is
    # exactly 0, so this form needs no rule for that case.  The device forms
    # use log, and return 0 for equal probabilities (quartet_device._term).
    return a * math.log1p(e)


@njit(cache=True, inline="always")
def _pair_term(p, q):
    """Return L(p, q) = p log1p(e) + q log1p(-e), e = (p - q) / (p + q)."""
    s = p + q
    if s == 0.0:
        return 0.0
    e = (p - q) / s
    return _divergence_term(p, e, s) + _divergence_term(q, -e, s)


@njit(cache=True, inline="always")
def _entry(topology, other, t):
    """The probability of type t for a quartet whose other types get
    ``other``."""
    if topology < 0:
        return 1.0 / 3.0
    if t == topology:
        return 1.0 - 2.0 * other
    return other


@njit(cache=True, parallel=True)
def _divergences_kernel(top1, x1, top2, x2, out):
    """The divergence in bits of each quartet, as the reference computes it."""
    for q in prange(x1.shape[0]):
        o1 = math.exp(-x1[q]) / 3.0
        o2 = math.exp(-x2[q]) / 3.0
        total = 0.0
        for t in range(3):
            total += _pair_term(_entry(top1[q], o1, t), _entry(top2[q], o2, t))
        out[q] = max(0.0, total / _TWO_LN2)


@njit(cache=True)
def _serial_mean(values):
    total = 0.0
    for v in values:
        total += v
    return total / values.shape[0]


@njit(cache=True, parallel=True)
def _anchor_divergences_kernel(top, x, anchor_top, anchor_x, out):
    """The divergence in bits of each quartet between a tree and each anchor.

    Row a of ``out`` gets the values that :func:`_divergences_kernel` gives
    for the tree first and anchor a second, with the same operations in the
    same order.  The kernel reads the terms of the tree once for all anchors.
    """
    n_anchors = anchor_x.shape[0]
    for q in prange(x.shape[0]):
        o1 = math.exp(-x[q]) / 3.0
        for a in range(n_anchors):
            o2 = math.exp(-anchor_x[a, q]) / 3.0
            total = 0.0
            for t in range(3):
                total += _pair_term(_entry(top[q], o1, t),
                                    _entry(anchor_top[a, q], o2, t))
            out[a, q] = max(0.0, total / _TWO_LN2)


@njit(cache=True, parallel=True)
def _other_probabilities(x, out):
    """Set out[q] to e^-x_q / 3 with the operations of the divergence kernels."""
    for q in prange(x.shape[0]):
        out[q] = math.exp(-x[q]) / 3.0


@njit(cache=True, parallel=True)
def _pair_distances_kernel(top, other, s, pairs, rho, out):
    """The distance of each listed pair of trees, from their terms.

    ``other`` holds e^-x / 3 of each quartet of each tree, the probability
    of each type that is not the type of the tree.  The pairs run in
    parallel.  The sum over the sample of one pair is serial and in sample
    order, so each value has the operations of :meth:`QuartetMetric.distance`
    in the same order.
    """
    n_quartets = top.shape[1]
    for p in prange(pairs.shape[0]):
        i = pairs[p, 0]
        j = pairs[p, 1]
        acc = 0.0
        for q in range(n_quartets):
            o1 = other[i, q]
            o2 = other[j, q]
            total = 0.0
            for t in range(3):
                total += _pair_term(_entry(top[i, q], o1, t),
                                    _entry(top[j, q], o2, t))
            acc += max(0.0, total / _TWO_LN2)
        shape = acc / n_quartets
        s1 = s[i]
        s2 = s[j]
        rate = 0.0
        if s1 + s2 != 0.0:
            diff = math.sqrt(s1) - math.sqrt(s2)
            rate = min(1.0, diff * diff / (s1 + s2))
        out[p] = math.sqrt((1.0 - rho) * shape + rho * rate)


@njit(cache=True)
def _anchor_distances(top, x, s, anchor_top, anchor_x, anchor_s, rho, out):
    """The distance from a tree to each anchor, from their terms.

    Each sum over the sample is serial and in sample order.  The rate term
    has the operations of :func:`quartet_reference.rate_term`.
    """
    n_anchors = anchor_x.shape[0]
    divergences = np.empty((n_anchors, x.shape[0]), dtype=np.float64)
    _anchor_divergences_kernel(top, x, anchor_top, anchor_x, divergences)
    for a in range(n_anchors):
        shape = _serial_mean(divergences[a])
        s2 = anchor_s[a]
        total = s + s2
        rate = 0.0
        if total != 0.0:
            diff = math.sqrt(s) - math.sqrt(s2)
            rate = min(1.0, diff * diff / total)
        out[a] = math.sqrt((1.0 - rho) * shape + rho * rate)


@njit(cache=True)
def _tree_anchor_distances(parent, edge_len, root, leaves, n_chunks, popcount4,
                           topology_of_pair, k, anchor_top, anchor_x, anchor_s,
                           rho, out):
    """The distance from a tree to each anchor, from the tree's arrays.

    The function reads the columns of the tree with :func:`_columns_kernel`,
    scales them with :func:`_scaled_lengths`, and computes the distances
    with :func:`_anchor_distances`.  The parallel parts run one after the
    other in one compiled call, so the threads do not wait for the
    interpreter between them.
    """
    n = leaves.shape[0]
    topology = np.empty(n, dtype=np.int8)
    central = np.empty(n, dtype=np.float64)
    pendant = np.empty(n, dtype=np.float64)
    _columns_kernel(parent, edge_len, root, leaves, n_chunks, popcount4,
                    topology_of_pair, topology, central, pendant)
    x = _scaled_lengths(central, pendant, k)
    s = _mean_total_length(central, pendant)
    _anchor_distances(topology, x, s, anchor_top, anchor_x, anchor_s, rho, out)


def _type_probabilities(topology, x):
    """The distribution of each quartet and its derivative in x, shape (N, 3).

    The type of the tree gets 1 - 2 e^-x / 3 with derivative 2 e^-x / 3.
    Each other type gets e^-x / 3 with derivative -e^-x / 3.  An unresolved
    quartet gets 1/3 for each type and derivative 0.
    """
    n = x.shape[0]
    other = np.exp(-x) / 3.0
    p = np.repeat(other[:, None], 3, axis=1)
    dp = np.repeat(-other[:, None], 3, axis=1)
    resolved = topology >= 0
    rows = np.nonzero(resolved)[0]
    p[rows, topology[rows]] = 1.0 - 2.0 * other[rows]
    dp[rows, topology[rows]] = 2.0 * other[rows]
    p[~resolved] = 1.0 / 3.0
    dp[~resolved] = 0.0
    return p.reshape(n, 3), dp.reshape(n, 3)


def _divergence_slope(top1, x1, top2, x2) -> np.ndarray:
    """dJ_q/dx1 of each quartet, in bits.

    dJ/dx1 = sum_t (d pi_1t/dx1) (1/2) log2(pi_1t / m_t), with m the mean of
    the two distributions (docs/theory/algebra/
    estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
    section 3b).  A type with probability zero adds zero.
    """
    p, dp = _type_probabilities(top1, x1)
    q, _dq = _type_probabilities(top2, x2)
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, dp * np.log2(p / m) / 2.0, 0.0)
    return terms.sum(axis=1)


def _rate_slopes(a: float, b: float) -> tuple[float, float]:
    """The derivatives of H^2(a, b) = (sqrt(a) - sqrt(b))^2 / (a + b).

    dH^2/da = -b (b - a) / (sqrt(a b) (a + b)^2), and dH^2/db is the same
    with a and b exchanged (docs/theory/algebra/
    estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
    section 3c).  When a or b is zero, the derivatives are not finite, and
    the function returns zeros.
    """
    if a <= 0.0 or b <= 0.0:
        return 0.0, 0.0
    root = math.sqrt(a * b) * (a + b) ** 2
    return -b * (b - a) / root, -a * (a - b) / root


def _divergence_curvatures(top1, x1, top2, x2):
    """The first and second derivatives of J_q in l = ln x, in bits.

    The function returns (g1, g2, h11, h22, h12), each float64 of shape (N,):
    g1 = dJ/dl1, g2 = dJ/dl2, h11 = d2J/dl1^2, h22 = d2J/dl2^2 and
    h12 = d2J/dl1 dl2.  With p and q the two distributions and m their mean,

        dJ/dp_t = (1/2) log2(p_t / m_t),
        d2J/dp_t^2 = (1 / (2 ln 2)) (1/p_t - 1/(2 m_t)),
        d2J/dp_t dq_t = -1 / (4 ln 2 m_t),

    and the derivatives of p in l are p' = x dp/dx and p'' = x (1 - x) dp/dx
    (docs/theory/algebra/
    estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
    section 3f).  A type with probability zero adds zero.
    """
    p, dp = _type_probabilities(top1, x1)
    q, dq = _type_probabilities(top2, x2)
    m = 0.5 * (p + q)
    x1c, x2c = x1[:, None], x2[:, None]
    dp_l, dq_l = x1c * dp, x2c * dq
    ddp_l, ddq_l = x1c * (1.0 - x1c) * dp, x2c * (1.0 - x2c) * dq
    ln2 = math.log(2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope_p = np.where(p > 0.0, np.log2(p / m) / 2.0, 0.0)
        slope_q = np.where(q > 0.0, np.log2(q / m) / 2.0, 0.0)
        bend_p = np.where(p > 0.0, (1.0 / p - 0.5 / m) / (2.0 * ln2), 0.0)
        bend_q = np.where(q > 0.0, (1.0 / q - 0.5 / m) / (2.0 * ln2), 0.0)
        cross = np.where(m > 0.0, -0.25 / (ln2 * m), 0.0)
    g1 = (slope_p * dp_l).sum(axis=1)
    g2 = (slope_q * dq_l).sum(axis=1)
    h11 = (bend_p * dp_l ** 2 + slope_p * ddp_l).sum(axis=1)
    h22 = (bend_q * dq_l ** 2 + slope_q * ddq_l).sum(axis=1)
    h12 = (cross * dp_l * dq_l).sum(axis=1)
    return g1, g2, h11, h22, h12


def _rate_curvatures(a: float, b: float) -> tuple[float, float, float]:
    """The second derivatives of H^2(a, b) = (sqrt(a) - sqrt(b))^2 / (a + b).

    The function returns (d2H^2/da^2, d2H^2/da db, d2H^2/db^2) (docs/theory/
    algebra/estabrook1985comparison-horvitz1952generalization-quartet-sample-
    scaling.py, section 3g).  When a or b is zero, the derivatives are not
    finite, and the function returns zeros.
    """
    if a <= 0.0 or b <= 0.0:
        return 0.0, 0.0, 0.0
    cube = (a + b) ** 3
    h_aa = -math.sqrt(b) * (3.0 * a * a - 6.0 * a * b - b * b) / (
        2.0 * a ** 1.5 * cube)
    h_ab = (a * a - 6.0 * a * b + b * b) / (2.0 * math.sqrt(a * b) * cube)
    h_bb = math.sqrt(a) * (a * a + 6.0 * a * b - 3.0 * b * b) / (
        2.0 * b ** 1.5 * cube)
    return h_aa, h_ab, h_bb


# -- the quality baseline ---------------------------------------------------------

@njit(cache=True, parallel=True)
def _baseline_kernel(other1, big1, weight1, other2, big2, weight2):
    """Return the weighted sum of B(x1, x2) over every pair of values.

    ``other`` holds the probability of each other type for each distinct x,
    ``big`` the probability of the type of the tree, and ``weight`` the
    number of quartets with that x.  For each pair, the kernel computes the
    divergences of the distributions (f, e, e) against (g, h, h) and against
    (h, g, h), in the order of the reference, and B = (J_same + 2 J_diff) / 3.
    """
    n1 = other1.shape[0]
    rows = np.empty(n1, dtype=np.float64)
    for i in prange(n1):
        row = 0.0
        for j in range(other2.shape[0]):
            j_same, j_diff = _type_divergences(other1[i], big1[i], other2[j], big2[j])
            row += weight2[j] * ((j_same + 2.0 * j_diff) / 3.0)
        rows[i] = weight1[i] * row
    total = 0.0
    for i in range(n1):
        total += rows[i]
    return total


@njit(cache=True, inline="always")
def _type_divergences(a, big_a, b, big_b):
    """Return (J_same, J_diff) in bits for the distributions (big_a, a, a)
    and (big_b, b, b), and (big_a, a, a) and (b, big_b, b)."""
    low = _pair_term(a, b)
    same = _pair_term(big_a, big_b)
    same += low
    same += low
    diff = _pair_term(big_a, b)
    diff += _pair_term(a, big_b)
    diff += low
    return max(0.0, same / _TWO_LN2), max(0.0, diff / _TWO_LN2)


@njit(cache=True, parallel=True)
def _row_moments_kernel(other1, big1, other2, big2, weight2):
    """Return the means over the second tree of B and of the second moment
    (J_same^2 + 2 J_diff^2) / 3, for each value of the first tree."""
    n1 = other1.shape[0]
    total2 = 0.0
    for j in range(other2.shape[0]):
        total2 += weight2[j]
    first = np.empty(n1, dtype=np.float64)
    second = np.empty(n1, dtype=np.float64)
    for i in prange(n1):
        s1 = 0.0
        s2 = 0.0
        for j in range(other2.shape[0]):
            j_same, j_diff = _type_divergences(other1[i], big1[i], other2[j], big2[j])
            s1 += weight2[j] * ((j_same + 2.0 * j_diff) / 3.0)
            s2 += weight2[j] * ((j_same * j_same + 2.0 * j_diff * j_diff) / 3.0)
        first[i] = s1 / total2
        second[i] = s2 / total2
    return first, second


@njit(cache=True, parallel=True)
def _type_contrast_kernel(other1, big1, other2, big2):
    """Return the matrix Delta = J_diff - J_same over two sets of values."""
    out = np.empty((other1.shape[0], other2.shape[0]), dtype=np.float64)
    for i in prange(other1.shape[0]):
        for j in range(other2.shape[0]):
            j_same, j_diff = _type_divergences(other1[i], big1[i], other2[j], big2[j])
            out[i, j] = j_diff - j_same
    return out


def unrelated_baseline(x1, x2) -> float:
    """Return the plug-in baseline E0 of the quality of a pair of trees.

    E0 = (1/N^2) sum_{q in Q} sum_{q' in Q} B(x1_q, x2_q'), with
    B(x1, x2) = (J_same + 2 J_diff) / 3 the expected divergence of a quartet
    whose type in the second tree is uniform and independent of its type in
    the first tree.  J_same is the divergence of the two distributions of a
    quartet with the same type, and J_diff with different types.  The
    function computes each divergence as the reference does.  Quartets with
    equal x have equal B, so the function computes B once for each pair of
    distinct values and weights it by the number of such pairs.  The cost is
    in proportion to the product of the numbers of distinct values, at most
    N^2.  The result does not change when x1 and x2 change places.

    E0 is the expected d_shape^2 of the two trees under a uniform relabeling
    of the taxa of the second tree.  It is exact when the sample is every
    quartet of the taxa, and an approximation otherwise.  E0 is zero only
    when every x of both trees is zero.  Derivation: docs/theory/algebra/
    endres2003metric-lin1991divergence-quartet-quality-baseline.py,
    sections 2 and 4.

    Parameters
    ----------
    x1, x2 : array_like of float
        The scaled lengths of the two trees on one sample, N >= 1 values each.

    Returns
    -------
    float
        E0, in [0, 2/3].
    """
    u1, w1 = np.unique(np.asarray(x1, dtype=np.float64), return_counts=True)
    u2, w2 = np.unique(np.asarray(x2, dtype=np.float64), return_counts=True)
    # B is symmetric, but its rounding is not.  The two sets of values go to
    # the kernel in one fixed order, so the result does not change when the
    # two trees change places.
    if (u1.shape[0], u1.tobytes()) > (u2.shape[0], u2.tobytes()):
        u1, w1, u2, w2 = u2, w2, u1, w1
    n2 = float(w1.sum()) * float(w2.sum())
    o1, b1 = _baseline_distribution(u1)
    o2, b2 = _baseline_distribution(u2)
    total = _baseline_kernel(o1, b1, w1.astype(np.float64),
                             o2, b2, w2.astype(np.float64))
    return total / n2


def _baseline_distribution(x):
    """Return the probabilities (other, big) of the distribution of each x.

    other = e^-x / 3 and big = 1 - 2 other, as :func:`tree_distributions`
    computes them.  At x = 0 both are exactly 1/3.  This is the uniform
    distribution that the metric gives to an unresolved quartet, whose
    central length is zero.  The value 1 - 2 (1/3) rounds to a value above
    1/3, so the function does not compute it.
    """
    other = np.exp(-x) / 3.0
    big = 1.0 - 2.0 * other
    big[x == 0.0] = 1.0 / 3.0
    return other, big


# -- the quality floor ------------------------------------------------------------

#: The positions of the six pairs of taxa of a quartet.
_POSITION_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
#: The pair of each position pair that is together for each topology code.
_TOGETHER = np.array([[1, 0, 0, 0, 0, 1],     # 0: ab|cd
                      [0, 1, 0, 0, 1, 0],     # 1: ac|bd
                      [0, 0, 1, 1, 0, 0]],    # 2: ad|bc
                     dtype=np.float64)


def _length_groups(x, resolved, bins, values=None):
    """Return the group of each resolved quartet and the length of each group.

    When the resolved quartets have at most ``bins`` distinct lengths, each
    distinct length is one group.  Otherwise the function makes ``bins``
    groups of equal count by quantiles, and each group takes the mean of its
    lengths.  ``values`` is np.unique of the resolved lengths when the caller
    has it already.
    """
    xr = x[resolved]
    if values is None:
        values = np.unique(xr)
    if values.shape[0] <= bins:
        return np.searchsorted(values, xr), values
    edges = np.quantile(xr, np.linspace(0.0, 1.0, bins + 1)[1:-1])
    group = np.searchsorted(edges, xr, side="right")
    count = np.bincount(group, minlength=bins)
    total = np.bincount(group, weights=xr, minlength=bins)
    keep = count > 0
    remap = np.cumsum(keep) - 1
    return remap[group], total[keep] / count[keep]


def length_groups(topology, x, bins: int = QUARTET_FLOOR_BINS) -> np.ndarray:
    """Return the length group of each quartet of one tree, in sample order.

    The groups are the groups that :func:`floor_variances` uses for V_pair.
    When the resolved quartets have at most ``bins`` distinct scaled lengths,
    each distinct length is one group, numbered in ascending order of length.
    Otherwise the resolved quartets go into ``bins`` groups of equal count by
    quantiles, and the empty groups are removed from the numbering.  Each
    unresolved quartet gets -1.

    Two readings of the floor of a pair agree within
    :func:`hifuku.precision.quartet_floor_error` only when both readings give
    each tree the same labels.

    Parameters
    ----------
    topology : array_like of int
        The topology codes of the tree on the sample.
    x : array_like of float
        The scaled lengths of the tree on the sample.
    bins : int
        The largest number of length groups.

    Returns
    -------
    np.ndarray
        int64, shape (N,).
    """
    t = np.asarray(topology, dtype=np.int8)
    xs = np.asarray(x, dtype=np.float64)
    resolved = t >= 0
    labels = np.full(xs.shape[0], -1, dtype=np.int64)
    if np.any(resolved):
        values = _resolved_values(xs, resolved, np.unique(xs))
        labels[resolved] = _length_groups(xs, resolved, bins, values)[0]
    return labels


def _resolved_values(x, resolved, values):
    """Return np.unique of the resolved lengths from ``values``, np.unique(x).

    An unresolved quartet has x = 0 exactly.  When every resolved quartet
    has x > 0, the distinct resolved lengths are the positive entries of
    ``values``, and the function returns them.  Otherwise it returns None,
    and the caller computes them.
    """
    if np.all(x[resolved] > 0.0) and np.all(x[~resolved] == 0.0):
        return values[values > 0.0]
    return None


class _GramMagnitudes(NamedTuple):
    """The magnitudes that the rounding bound of the floor reads from one tree.

    ``gram`` is 2 |H|'|H|, ``counts`` the number of resolved quartets in each
    group, and ``terms`` the largest number of quartets that add to one
    entry of H.
    """

    gram: np.ndarray
    counts: np.ndarray
    terms: int


def _pair_gram(pair_index, n_pairs, topology, x, scale, bins, values=None,
               magnitudes=False):
    """Return M = 2 H'H and the group lengths of one tree.

    H[pair, group] is ``scale`` times the sum of p_q(pair) = P - 1/3 over the
    resolved quartets of the group that hold the pair.  P is 1 when the tree
    puts the two taxa of the pair together in the quartet.  An unresolved
    quartet adds nothing.  The factor 2 counts both orders of each pair.
    ``values`` is as for :func:`_length_groups`.  When ``magnitudes`` is
    true, the function also returns the :class:`_GramMagnitudes` of the tree.
    """
    from scipy import sparse

    resolved = topology >= 0
    group, lengths = _length_groups(x, resolved, bins, values)
    p = _TOGETHER[topology[resolved].astype(np.int64)] - 1.0 / 3.0
    rows = pair_index[resolved].ravel()
    cols = np.repeat(group, 6)
    shape = (n_pairs, lengths.shape[0])
    H = sparse.coo_matrix((scale * p.ravel(), (rows, cols)), shape=shape).tocsr()
    gram = 2.0 * (H.T @ H).toarray()
    if not magnitudes:
        return gram, lengths
    abs_h = sparse.coo_matrix((np.abs(scale * p.ravel()), (rows, cols)),
                              shape=shape).tocsr()
    terms = sparse.coo_matrix((np.ones(rows.shape[0]), (rows, cols)),
                              shape=shape).tocsr()
    return gram, lengths, _GramMagnitudes(
        2.0 * (abs_h.T @ abs_h).toarray(),
        np.bincount(group, minlength=lengths.shape[0]),
        int(terms.max()) if terms.nnz else 0)


class _FloorParts(NamedTuple):
    """The inputs of the floor of a pair, with the trees in their fixed order."""

    n: int
    m: int
    top1: np.ndarray
    x1: np.ndarray
    top2: np.ndarray
    x2: np.ndarray
    pair_index: np.ndarray
    n_pairs: int
    w1: np.ndarray
    d1: tuple
    w2: np.ndarray
    d2: tuple
    values1: np.ndarray | None
    values2: np.ndarray | None

    @property
    def resolved(self) -> bool:
        """Whether both trees resolve a quartet of the sample, so V_pair can
        be nonzero."""
        return bool(np.any(self.top1 >= 0) and np.any(self.top2 >= 0))

    def scales(self) -> tuple[float, float]:
        """The scales of H for the first and the second tree."""
        return 1.0 / self.n, math.comb(self.m, 2) / (6.0 * self.n)


def _floor_parts(quartets, n_taxa, top1, x1, top2, x2) -> _FloorParts:
    """Return the :class:`_FloorParts` of a pair of trees on a sample."""
    q = np.ascontiguousarray(quartets, dtype=np.int64)
    t1 = np.asarray(top1, dtype=np.int8)
    t2 = np.asarray(top2, dtype=np.int8)
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)

    # The two trees go to the computation in one fixed order, so the rounding
    # and the result do not change when the trees change places.
    if (x1.tobytes(), t1.tobytes()) > (x2.tobytes(), t2.tobytes()):
        t1, x1, t2, x2 = t2, x2, t1, x1

    taxa = np.unique(q)
    pos = np.searchsorted(taxa, q)
    k = taxa.shape[0]
    pair_index = np.stack([pos[:, i] * (2 * k - pos[:, i] - 1) // 2 + (pos[:, j] - pos[:, i] - 1)
                           for i, j in _POSITION_PAIRS], axis=1)
    # The distinct lengths of each tree, their counts and their
    # distributions are computed once, for both orders of V_quartet and for
    # the length groups of V_pair.
    u1, w1 = np.unique(x1, return_counts=True)
    u2, w2 = np.unique(x2, return_counts=True)
    return _FloorParts(q.shape[0], int(n_taxa), t1, x1, t2, x2, pair_index,
                       k * (k - 1) // 2, w1, _baseline_distribution(u1),
                       w2, _baseline_distribution(u2),
                       _resolved_values(x1, t1 >= 0, u1),
                       _resolved_values(x2, t2 >= 0, u2))


def floor_variances(quartets, n_taxa: int, top1, x1, top2, x2,
                    bins: int = QUARTET_FLOOR_BINS) -> tuple[float, float]:
    """Return (V_pair, V_quartet) of the quality floor of a pair of trees.

    V_pair = (9/8) tr(Delta' M1 Delta M2) / (m (m - 3)) is the variance of
    the part of d_shape^2 that comes from pairs of taxa, under a uniform
    relabeling of the taxa of the second tree.  M1 uses the scale 1/N and M2
    the scale C(m, 2) / (6 N), the estimate of a mean over every quartet
    that holds the pair.  Delta = J_diff - J_same at the group lengths.
    V_quartet = (1/N^2) sum_q v_q, with v_q the variance of the divergence of
    quartet q over the lengths of the other tree and a uniform type.  Each
    v_q is clamped at 0 against rounding.

    The result does not change when the trees change places.  V_pair is
    symmetric, and the function puts the two trees in one fixed order before
    it computes V_pair, so its rounding is also the same.  V_quartet over
    the second tree differs from V_quartet over the first tree, so the
    function returns the larger of the two values.  This is the
    conservative choice under Cantelli's inequality.  When a tree has more
    than ``bins`` distinct lengths among its resolved quartets, V_pair uses
    grouped lengths (see QUARTET_FLOOR_BINS).

    Derivation: docs/theory/algebra/
    hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py,
    sections 3 to 5.

    Parameters
    ----------
    quartets : np.ndarray
        int64, shape (N, 4), the sample.  N >= 1.
    n_taxa : int
        m, the number of taxa of the relabeling, m >= 4.
    top1, x1, top2, x2 : array_like
        The topology codes and scaled lengths of the two trees on the sample.
    bins : int
        The largest number of length groups of each tree.

    Returns
    -------
    tuple of float
    """
    f = _floor_parts(quartets, n_taxa, top1, x1, top2, x2)
    v_pair = 0.0
    if f.resolved:
        scale1, scale2 = f.scales()
        M1, g1 = _pair_gram(f.pair_index, f.n_pairs, f.top1, f.x1, scale1, bins,
                            f.values1)
        M2, g2 = _pair_gram(f.pair_index, f.n_pairs, f.top2, f.x2, scale2, bins,
                            f.values2)
        v_pair = _pair_variance(M1, _group_contrast(g1, g2), M2, f.m)
    v_quartet = max(_quartet_variance(f.w1, f.d1, f.w2, f.d2, f.n),
                    _quartet_variance(f.w2, f.d2, f.w1, f.d1, f.n))
    return v_pair, v_quartet


def _group_contrast(g1, g2):
    """Return Delta = J_diff - J_same at the group lengths of the two trees."""
    o1, b1 = _baseline_distribution(g1)
    o2, b2 = _baseline_distribution(g2)
    return _type_contrast_kernel(o1, b1, o2, b2)


def _pair_variance(M1, contrast, M2, m: int) -> float:
    """Return V_pair = (9/8) tr(Delta' M1 Delta M2) / (m (m - 3))."""
    trace = float(np.sum((contrast.T @ M1 @ contrast) * M2))
    return 9.0 / 8.0 * trace / (m * (m - 3))


def _quartet_variance(w_rows, d_rows, w_cols, d_cols, n: int) -> float:
    """Return (1/N^2) sum_q v_q, with v_q the variance of the divergence of
    quartet q of the first tree over the lengths of the second tree.

    Each tree is given by the counts of its distinct lengths and their
    distributions (other, big) from :func:`_baseline_distribution`.  Each
    v_q is clamped at 0, because the computed difference of the two moments
    can round below 0 when the true variance is 0.
    """
    o1, b1 = d_rows
    o2, b2 = d_cols
    first, second = _row_moments_kernel(o1, b1, o2, b2,
                                        w_cols.astype(np.float64))
    v = np.maximum(second - first * first, 0.0)
    return float(np.sum(w_rows * v)) / (n * n)


def quality_floor(quartets, n_taxa: int, top1, x1, top2, x2, baseline: float,
                  delta: float = QUARTET_QUALITY_DELTA,
                  bins: int = QUARTET_FLOOR_BINS) -> float:
    """Return the quality floor q_min of a pair of trees.

    q_min = sqrt((1 - delta)/delta) sqrt(V_pair + V_quartet) / E0, with the
    variances of :func:`floor_variances` and E0 the baseline of the pair.  A
    pair passes when its quality is above q_min.  By Cantelli's inequality,
    an unrelated pair passes with probability at most delta, apart from the
    parts that the derivation does not fix.  These parts are a remainder of
    the variance, and the offset b = E0 - E[d_shape^2] of the mean under the
    relabeling.  The derivation gives q_min = b / E0 + (the term above); the
    function uses the declared value b = 0.  b is not 0 when the sample is
    not every quartet, because the relabeled quartets are not the sampled
    ones and the mean quartet length of the second tree changes with the
    relabeling.  The floor does not change when the trees change places.
    The floor can be above 1, and then no pair passes.

    When E0 = 0, no sampled quartet is resolved in either tree, the metric
    reads nothing, and the function returns infinity.

    Derivation: docs/theory/algebra/
    hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py,
    section 6.

    Parameters
    ----------
    quartets, n_taxa, top1, x1, top2, x2, bins
        As for :func:`floor_variances`.
    baseline : float
        E0 of the pair, from :func:`unrelated_baseline`.
    delta : float
        The false-pass level, in (0, 1).

    Returns
    -------
    float
    """
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), not {delta}")
    if baseline == 0.0:
        return math.inf
    v_pair, v_quartet = floor_variances(quartets, n_taxa, top1, x1, top2, x2, bins)
    return math.sqrt((1.0 - delta) / delta) * math.sqrt(v_pair + v_quartet) / baseline


# -- the sample ---------------------------------------------------------------------

class QuartetSample:
    """The fixed quartet sample of a taxon set.

    The rows are those of :func:`quartet_reference.sample` for the same taxa,
    n and salt.  The sample depends only on the set of taxa, not on their
    order or on repeated indices.

    Parameters
    ----------
    taxa_global : iterable of int
        Global taxon indices.
    n : int
        The sample size.  When the taxa give at most n quartets, the sample
        holds each quartet once.
    salt : int
        The salt of the sample seed.

    Attributes
    ----------
    taxa : tuple of int
        The distinct taxa, in ascending order.
    n, salt : int
        As given.
    quartets : np.ndarray
        int64, shape (min(n, C(m, 4)), 4), read-only.
    """

    __slots__ = ("taxa", "n", "salt", "quartets")

    def __init__(self, taxa_global, n: int = QUARTET_N, salt: int = QUARTET_SALT):
        self.taxa = tuple(sorted({int(t) for t in taxa_global}))
        self.n = int(n)
        self.salt = int(salt)
        self.quartets = _sample_rows(self.taxa, self.n, self.salt)

    def __len__(self) -> int:
        return self.quartets.shape[0]

    def __repr__(self) -> str:
        return (f"QuartetSample({len(self.taxa)} taxa, {len(self)} quartets, "
                f"n={self.n}, salt={self.salt:#x})")


def placement_taxa(gene_taxa, anchor_trees) -> tuple:
    """Return the placement taxa of a gene on a chart.

    The placement taxa are the taxa that the gene shares with each anchor
    tree of the chart.

    Parameters
    ----------
    gene_taxa : iterable of int
        The global taxon indices of the gene.
    anchor_trees : sequence of HifukuTree
        The anchor trees of the chart, with ``global_leaf_indices`` set.

    Returns
    -------
    tuple of int
        The placement taxa, in ascending order.
    """
    held = {int(t) for t in gene_taxa}
    for tree in anchor_trees:
        held &= {int(t) for t in tree.global_leaf_indices[:tree.n_leaves]}
    return tuple(sorted(held))


def placement_sample(gene_taxa, anchor_trees, *, n: int = QUARTET_N,
                     salt: int = QUARTET_SALT,
                     min_taxa: int = QUARTET_MIN_TAXA) -> "QuartetSample | None":
    """Return the quartet sample that places a gene on a chart.

    The sample is drawn from the placement taxa of :func:`placement_taxa`.
    The trees of the gene and the three anchors are all compared on this one
    sample, so their distances embed together in the plane.  The sample
    depends only on the taxa, so a gene added later gets the same sample.

    Parameters
    ----------
    gene_taxa : iterable of int
        The global taxon indices of the gene.
    anchor_trees : sequence of HifukuTree
        The anchor trees of the chart, with ``global_leaf_indices`` set.
    n, salt : int
        The sample size and the salt of the sample seed of the framework.
    min_taxa : int
        The least number of placement taxa.

    Returns
    -------
    QuartetSample or None
        The sample, or None when there are fewer than ``min_taxa`` placement
        taxa.
    """
    taxa = placement_taxa(gene_taxa, anchor_trees)
    if len(taxa) < min_taxa:
        return None
    return QuartetSample(taxa, n=n, salt=salt)


def scale_constant(anchor_trees, n: int = QUARTET_N, salt: int = QUARTET_SALT,
                   labels=None) -> float:
    """Return the scale constant k_F = x* r_F of a framework.

    The function computes the value of :func:`quartet_reference.scale_constant`
    with the compiled columns of :func:`quartet_columns`.  For each anchor
    tree A, it reads the columns on the sample of the taxa of A, and computes
    s_A, the mean total quartet length, and cbar_A, the mean central length,
    with the sums in sample order.  r_F is exp(fsum(ln(s_A / cbar_A)) /
    n_anchors).  The result is deterministic.  It can differ from the
    reference in the last bits, because the columns add the edge lengths in a
    different order.

    The sample of an anchor is a function of the global indices of its taxa.
    So k_F depends on the global taxon numbering of the framework, and two
    frameworks give the same k_F only when they number the taxa the same way.

    Parameters
    ----------
    anchor_trees : sequence of HifukuTree
        The anchor tree of each gene of the framework.
    n, salt : int
        The sample size and the salt of the sample seed.
    labels : sequence of str, optional
        The gene label of each anchor tree, for the error messages.

    Returns
    -------
    float
        k_F.

    Raises
    ------
    ValueError
        If there is no anchor tree, if an anchor has fewer than four taxa, or
        if an anchor has cbar_A = 0 (every sampled quartet unresolved) or
        s_A = 0 (every sampled edge zero).  The message names the anchor.
    """
    trees = list(anchor_trees)
    if not trees:
        raise ValueError("the scale constant needs at least one anchor tree")
    if labels is not None and len(labels) != len(trees):
        raise ValueError(f"{len(trees)} anchor trees and {len(labels)} labels; "
                         f"they must match")
    logs = []
    for index, tree in enumerate(trees):
        name = f"{labels[index]!r}" if labels is not None else f"{index}"
        taxa = tuple(sorted({int(g) for g in
                             tree.global_leaf_indices[:tree.n_leaves]}))
        quartets = _sample_rows(taxa, int(n), int(salt))
        if quartets.shape[0] == 0:
            raise ValueError(
                f"anchor {name} has {len(taxa)} taxa, and a quartet needs four")
        _topology, central, pendant = quartet_columns(tree, quartets)
        s = float(_mean_total_length(central, pendant))
        cbar = float(_serial_mean(central))
        if s == 0.0:
            raise ValueError(
                f"anchor {name} has every sampled edge of length zero")
        if cbar == 0.0:
            raise ValueError(
                f"anchor {name} has no resolved quartet in its sample: every "
                f"sampled central length is zero")
        logs.append(math.log(s / cbar))
    return QUARTET_X_STAR * math.exp(math.fsum(logs) / len(logs))


_GOLDEN_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
#: The bits of one local taxon index in the key of a row.  A row key packs
#: the four sorted local indices, so the compiled draw takes up to 2^16 taxa.
_KEY_BITS = 16


@njit(cache=True)
def _finalize64(z):
    """The three mixing rounds of SplitMix64 on a uint64 word."""
    z = (z ^ (z >> np.uint64(30))) * _MIX1
    z = (z ^ (z >> np.uint64(27))) * _MIX2
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _draw_rows(taxa, n, seed):
    """Draw the rows of rule 4 of :func:`quartet_reference.sample`.

    The generator, the bounded draw, the rejection of a repeated index in a
    row, the rejection of a repeated row and the order of first appearance
    are those of the reference.  The bounded draw rejects a word u while
    u >= m floor(2^64 / m).  When m is a power of two, that limit is 2^64,
    and no word is rejected.  Otherwise the limit is m floor((2^64 - 1) / m),
    which has the same value and fits in 64 bits.  A row is kept in an open
    hash table by a key that packs its four sorted local indices.
    """
    m = taxa.shape[0]
    um = np.uint64(m)
    power_of_two = (m & (m - 1)) == 0
    limit = um * (np.uint64(0xFFFFFFFFFFFFFFFF) // um)
    size = 1
    while size < 4 * n:
        size *= 2
    mask = np.uint64(size - 1)
    table = np.zeros(size, dtype=np.uint64)
    out = np.empty((n, 4), dtype=np.int64)
    held = np.empty(4, dtype=np.int64)
    state = seed
    rows = 0
    while rows < n:
        count = 0
        while count < 4:
            state = state + _GOLDEN_GAMMA
            u = _finalize64(state)
            if not power_of_two:
                while u >= limit:
                    state = state + _GOLDEN_GAMMA
                    u = _finalize64(state)
            i = np.int64(u % um)
            fresh = True
            for j in range(count):
                if held[j] == i:
                    fresh = False
            if fresh:
                held[count] = i
                count += 1
        # An insertion sort of the four indices.  A NumPy sort in a cached
        # function is the sorting template that tests/test_numba_cache_lock.py
        # allows in one function only.
        row = held.copy()
        for a in range(1, 4):
            v = row[a]
            b = a - 1
            while b >= 0 and row[b] > v:
                row[b + 1] = row[b]
                b -= 1
            row[b + 1] = v
        key = np.uint64(0)
        for j in range(4):
            key = (key << np.uint64(_KEY_BITS)) | np.uint64(row[j])
        # Distinct indices make the key differ from every bit set, so key + 1
        # is never 0, the mark of an empty slot.
        stored = key + np.uint64(1)
        slot = _finalize64(key) & mask
        repeated = False
        while table[slot] != np.uint64(0):
            if table[slot] == stored:
                repeated = True
                break
            slot = (slot + np.uint64(1)) & mask
        if repeated:
            continue
        table[slot] = stored
        for j in range(4):
            out[rows, j] = taxa[row[j]]
        rows += 1
    return out


def sample_rows(taxa_global, n: int = QUARTET_N,
                salt: int = QUARTET_SALT) -> np.ndarray:
    """Return the fixed quartet sample of a taxon set.

    The rows are equal to those of :func:`quartet_reference.sample` for the
    same taxa, n and salt.  The function uses the reference for rules 1 to
    3 (fewer than four taxa, or every quartet), and for more than 2^16 taxa.
    It draws the rows of rule 4 with a compiled kernel.

    Returns
    -------
    np.ndarray
        int64, shape (min(n, C(m, 4)), 4).
    """
    taxa = sorted({int(t) for t in taxa_global})
    m = len(taxa)
    if m < 4 or math.comb(m, 4) <= n or m > (1 << _KEY_BITS):
        return _reference.sample(taxa, n, salt)
    seed = np.uint64(_reference.sample_seed(taxa, salt))
    return _draw_rows(np.array(taxa, dtype=np.int64), int(n), seed)


@functools.lru_cache(maxsize=256)
def _sample_rows(taxa: tuple, n: int, salt: int) -> np.ndarray:
    """The sample of a taxon set, kept for repeated pairs."""
    rows = sample_rows(taxa, n, salt)
    rows.setflags(write=False)
    return rows


# -- the metric ---------------------------------------------------------------------

class QuartetTerms(NamedTuple):
    """The parts of the quartet distance of one pair of trees.

    Attributes
    ----------
    shape : float
        d_shape^2, the mean divergence over the sample.
    rate : float
        H^2, the rate term.
    baseline : float
        E0, the plug-in baseline of d_shape^2 for unrelated trees.
    """

    shape: float
    rate: float
    baseline: float


class AnchorTable(NamedTuple):
    """The terms of the anchors of one gene and chart on its sample.

    Attributes
    ----------
    quartets : np.ndarray
        int64, shape (N, 4).  The rows of the sample.
    topology : np.ndarray
        int8, shape (n_anchors, N).  The topology code of each quartet of
        each anchor.
    x : np.ndarray
        float64, shape (n_anchors, N).  The scaled length x_q of each quartet
        of each anchor.
    s : np.ndarray
        float64, shape (n_anchors,).  The mean total quartet length of each
        anchor on the sample.
    """

    quartets: np.ndarray
    topology: np.ndarray
    x: np.ndarray
    s: np.ndarray


class SecondOrderTerms(NamedTuple):
    """The second-order terms of the squared distances from a tree to anchors.

    For n anchors, zeta is the vector of the deviations of 1 + 3n sample
    means from their means over all quartets, in this order: u_T, then u_A
    of each anchor, then dg_T of each anchor, then dg_A of each anchor.  u
    is s / S - 1 of a tree, with s the mean total quartet length on the
    sample.  dg_T and dg_A are the deviations of the sample means of the
    slopes of J_q in ln x_T and in ln x_A, for the pair of the tree and
    that anchor.  The second-order term of the squared distance to anchor j
    is (1/2) zeta^T forms[j] zeta (docs/theory/algebra/
    estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
    section 3h).

    Attributes
    ----------
    values : np.ndarray
        float64, shape (1 + 3n, N).  Row r holds the value per quartet whose
        sample mean has deviation zeta_r.
    forms : np.ndarray
        float64, shape (n, 1 + 3n, 1 + 3n).  The symmetric matrix E_j of
        each anchor.
    """

    values: np.ndarray
    forms: np.ndarray


class QuartetAssessment(NamedTuple):
    """The distance, the quality and the quality floor of one pair of trees.

    Attributes
    ----------
    distance : float
        d, as a call of the metric gives it.
    quality : float
        The quality, as a call of the metric gives it.
    floor : float
        q_min of :func:`quality_floor`.
    """

    distance: float
    quality: float
    floor: float

    @property
    def passes(self) -> bool:
        """True when the quality is above the floor."""
        return self.quality > self.floor


@dataclasses.dataclass(frozen=True, kw_only=True)
class QuartetMetric:
    """The quartet Jensen-Shannon distance, an implementation of TreeMetric.

    A call on two trees returns (d, quality), with

        d^2 = (1 - rho) d_shape^2 + rho H^2,
        quality = clip(1 - d_shape^2 / E0, 0, 1).

    E0 is the plug-in baseline of :func:`unrelated_baseline`.  It does not
    include the rate term, because a relabeling of the taxa does not change
    the expected rate term.  When E0 = 0, both trees leave every quartet of
    the sample unresolved, so they have the same distributions there, and
    the quality is 1.

    The trees are compared on ``sample`` when it is set.  When it is None,
    they are compared on the sample of the taxa that they share, with the
    metric's n and salt.  A pair that shares fewer than four taxa has no
    quartet, and the call returns (NaN, 0.0).

    Parameters
    ----------
    k : float
        The scale constant of the framework, k > 0.  Use
        :meth:`from_anchors` to compute it from the anchor trees.
    rho : float
        The weight of the rate term, in [0, 1].
    sample : QuartetSample or None
        The fixed sample, or None to sample the shared taxa of each pair.
    n : int
        The sample size when ``sample`` is None.
    salt : int
        The salt of the sample seed when ``sample`` is None.
    """

    k: float
    rho: float = QUARTET_RHO
    sample: QuartetSample | None = None
    n: int = QUARTET_N
    salt: int = QUARTET_SALT

    def __post_init__(self):
        if not (math.isfinite(self.k) and self.k > 0.0):
            raise ValueError(f"the scale constant k must be finite and positive, "
                             f"not {self.k}")
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], not {self.rho}")

    @classmethod
    def from_anchors(cls, anchor_trees, *, rho: float = QUARTET_RHO,
                     n: int = QUARTET_N, salt: int = QUARTET_SALT,
                     labels=None) -> "QuartetMetric":
        """Return the metric of a framework, with k from its anchor trees.

        k is :func:`scale_constant` of the anchor trees with the same n and
        salt.  For a framework, give the anchor tree of every gene, so that k
        is known before the chart search.  The chart search and
        ``Framework.build`` then use this one value.  ``labels`` names each
        anchor tree in an error message.  k depends on the global taxon
        numbering of the trees, because each sample does.

        Raises
        ------
        ValueError
            For the reasons of :func:`scale_constant`.
        """
        k = scale_constant(anchor_trees, n=n, salt=salt, labels=labels)
        return cls(k=k, rho=rho, n=n, salt=salt)

    def with_sample(self, sample: QuartetSample | None) -> "QuartetMetric":
        """Return a copy of the metric that compares trees on ``sample``."""
        return dataclasses.replace(self, sample=sample)

    def _sample_and_taxa(self, t1, t2) -> tuple[np.ndarray, int]:
        """Return the sample of a pair and the number of taxa it is drawn from."""
        if self.sample is not None:
            return self.sample.quartets, len(self.sample.taxa)
        g1 = t1.global_leaf_indices[:t1.n_leaves]
        g2 = t2.global_leaf_indices[:t2.n_leaves]
        shared = tuple(int(t) for t in np.intersect1d(g1, g2))
        return _sample_rows(shared, int(self.n), int(self.salt)), len(shared)

    def _sample_for(self, t1, t2) -> np.ndarray:
        return self._sample_and_taxa(t1, t2)[0]

    def _shape_and_rate(self, t1, t2):
        """Return (d_shape^2, H^2, columns), or None when the sample is empty.

        ``columns`` is (quartets, m, top1, x1, top2, x2).
        """
        quartets, n_taxa = self._sample_and_taxa(t1, t2)
        if quartets.shape[0] == 0:
            return None
        top1, x1, s1 = self._tree_terms(t1, quartets)
        top2, x2, s2 = self._tree_terms(t2, quartets)
        shape, rate = self._pair_terms(top1, x1, s1, top2, x2, s2)
        return shape, rate, (quartets, n_taxa, top1, x1, top2, x2)

    def _tree_terms(self, tree, quartets):
        """Return (topology, x, s) of one tree on the sample."""
        topology, central, pendant = quartet_columns(tree, quartets)
        return (topology, _scaled_lengths(central, pendant, float(self.k)),
                float(_mean_total_length(central, pendant)))

    @staticmethod
    def _pair_terms(top1, x1, s1, top2, x2, s2):
        """Return (d_shape^2, H^2) of two trees from their terms."""
        divergences = np.empty(top1.shape[0], dtype=np.float64)
        _divergences_kernel(top1, x1, top2, x2, divergences)
        return float(_serial_mean(divergences)), _reference.rate_term(s1, s2)

    def distance_matrix(self, trees, columns: dict | None = None) -> np.ndarray:
        """Return the distances among trees on the fixed sample of the metric.

        The function reads the columns of each tree once and uses them for
        every pair.  Entry (i, j) is the value of ``distance(trees[i],
        trees[j])``, bit for bit.  The function does not compute the quality.

        Parameters
        ----------
        trees : sequence of HifukuTree
            The trees, with ``global_leaf_indices`` set.
        columns : dict, optional
            A store of the terms of each tree on a sample, kept by the caller
            across calls.  The key is the identity of the tree with the
            sample and the constants of the metric.  The store is valid only
            while the trees stay alive and do not change.

        Returns
        -------
        numpy.ndarray
            The (n, n) symmetric matrix of distances, with a zero diagonal.
            Every entry off the diagonal is NaN when the sample is empty.

        Raises
        ------
        ValueError
            If the metric has no fixed sample.
        """
        if self.sample is None:
            raise ValueError("distance_matrix needs a metric with a fixed "
                             "sample; use with_sample first")
        trees = list(trees)
        n = len(trees)
        out = np.zeros((n, n), dtype=np.float64)
        quartets = self.sample.quartets
        if quartets.shape[0] == 0:
            out[~np.eye(n, dtype=bool)] = np.nan
            return out
        sample_key = (self.sample.taxa, self.sample.n, self.sample.salt,
                      float(self.k))
        terms = []
        for tree in trees:
            key = (id(tree), sample_key)
            found = None if columns is None else columns.get(key)
            if found is None:
                found = self._tree_terms(tree, quartets)
                if columns is not None:
                    # The tree is kept with its terms, so that its identity
                    # cannot pass to another tree while the entry lives.
                    columns[key] = (found, tree)
            else:
                found = found[0]
            terms.append(found)
        for i in range(n):
            for j in range(i + 1, n):
                shape, rate = self._pair_terms(*terms[i], *terms[j])
                out[i, j] = out[j, i] = math.sqrt(
                    (1.0 - self.rho) * shape + self.rho * rate)
        return out

    def anchor_table(self, anchors) -> "AnchorTable":
        """Return the terms of each anchor on the fixed sample of the metric.

        For each anchor and each quartet of the sample, the table holds the
        topology and the scaled length x_q, with the mean total quartet
        length s of the anchor on that sample and the scale constant of the
        metric.  The anchors do not change during a survey, so a caller
        computes the table once and gives it to :meth:`anchor_distances` at
        each step.

        Parameters
        ----------
        anchors : sequence of HifukuTree
            The anchor trees, with ``global_leaf_indices`` set.

        Returns
        -------
        AnchorTable

        Raises
        ------
        ValueError
            If the metric has no fixed sample, or if the sample is empty.
        """
        if self.sample is None:
            raise ValueError("anchor_table needs a metric with a fixed sample; "
                             "use with_sample first")
        quartets = self.sample.quartets
        if quartets.shape[0] == 0:
            raise ValueError("anchor_table needs a sample with at least one "
                             "quartet")
        terms = [self._tree_terms(tree, quartets) for tree in anchors]
        topology = np.ascontiguousarray(np.stack([t[0] for t in terms]))
        x = np.ascontiguousarray(np.stack([t[1] for t in terms]))
        s = np.array([t[2] for t in terms], dtype=np.float64)
        for array in (topology, x, s):
            array.setflags(write=False)
        return AnchorTable(quartets=quartets, topology=topology, x=x, s=s)

    def anchor_distances(self, tree, table: "AnchorTable") -> np.ndarray:
        """Return the distance from a tree to each anchor of a table.

        The function reads the quartet columns of the tree once, on the
        sample of the table, and computes the mean total quartet length of
        the tree again from them.  Entry a is the value of
        ``distance(tree, anchors[a])`` on that sample, bit for bit.  A sample
        of at most ``QUARTET_SERIAL_MAX_QUARTETS`` quartets runs on one
        thread.  The result does not depend on the number of threads.

        Parameters
        ----------
        tree : HifukuTree
            The tree, with ``global_leaf_indices`` set.  It must hold every
            taxon of the sample.
        table : AnchorTable
            The table from :meth:`anchor_table`, with the same k and rho.

        Returns
        -------
        np.ndarray
            float64, shape (n_anchors,).
        """
        quartets = table.quartets
        leaves = _leaf_nodes(tree, quartets)
        out = np.empty(table.s.shape[0], dtype=np.float64)
        threads = numba.get_num_threads()
        serial = quartets.shape[0] <= QUARTET_SERIAL_MAX_QUARTETS
        if serial:
            numba.set_num_threads(1)
        try:
            n_chunks = max(1, min(numba.get_num_threads(), quartets.shape[0]))
            _tree_anchor_distances(
                np.ascontiguousarray(tree.parent, dtype=np.int32),
                np.ascontiguousarray(tree.edge_len, dtype=np.float64),
                int(tree.root), leaves, n_chunks, _POPCOUNT4,
                _TOPOLOGY_OF_PAIR, float(self.k), table.topology, table.x,
                table.s, float(self.rho), out)
        finally:
            if serial:
                numba.set_num_threads(threads)
        return out

    def squared_distance_terms(self, tree, anchors) -> np.ndarray:
        """Return the first-order value per quartet of each squared distance.

        Entry (j, q) is y_jq.  To first order about the population, the
        squared distance from ``tree`` to anchor j on a sample is the sample
        mean of y_jq, up to a constant (docs/theory/algebra/
        estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
        section 3d).  With T the tree, A anchor j, t_q = c_q + p_q, and S the
        mean of t_q,

            Y_jq = J_jq - beta_T (tT_q / S_T - 1) - beta_A (tA_q / S_A - 1),
            y_jq = (1 - rho) Y_jq + rho (h_a (tT_q - S_T) + h_b (tA_q - S_A)).

        beta is the mean of x_q dJ_q/dx_q for the tree or the anchor
        (lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py,
        section 5), and h_a and h_b are the derivatives of the rate term in
        s_T and s_A (section 3c).  The derivation takes S and beta over all
        quartets.  This function uses their values on the sample, so the
        result is a plug-in estimate.  A tree with S = 0 has x = 0, so its
        terms in t/S are zero.

        Parameters
        ----------
        tree : HifukuTree
            The tree, with ``global_leaf_indices`` set.
        anchors : sequence of HifukuTree
            The anchor trees, with ``global_leaf_indices`` set.

        Returns
        -------
        np.ndarray
            float64, shape (n_anchors, N).

        Raises
        ------
        ValueError
            If the metric has no fixed sample, or if the sample is empty.
        """
        if self.sample is None:
            raise ValueError("squared_distance_terms needs a metric with a fixed "
                             "sample; use with_sample first")
        quartets = self.sample.quartets
        if quartets.shape[0] == 0:
            raise ValueError("squared_distance_terms needs a sample with at least "
                             "one quartet")

        def parts(t):
            topology, central, pendant = quartet_columns(t, quartets)
            total = central + pendant
            s = float(_mean_total_length(central, pendant))
            relative = total / s - 1.0 if s > 0.0 else np.zeros_like(total)
            return (topology, _scaled_lengths(central, pendant, float(self.k)),
                    total, s, relative)

        top_t, x_t, total_t, s_t, rel_t = parts(tree)
        rho = float(self.rho)
        out = np.empty((len(anchors), quartets.shape[0]), dtype=np.float64)
        for j, anchor in enumerate(anchors):
            top_a, x_a, total_a, s_a, rel_a = parts(anchor)
            divergence = np.empty(quartets.shape[0], dtype=np.float64)
            _divergences_kernel(top_t, x_t, top_a, x_a, divergence)
            beta_t = float(np.mean(x_t * _divergence_slope(top_t, x_t, top_a, x_a)))
            beta_a = float(np.mean(x_a * _divergence_slope(top_a, x_a, top_t, x_t)))
            y = divergence - beta_t * rel_t - beta_a * rel_a
            if rho > 0.0:
                h_a, h_b = _rate_slopes(s_t, s_a)
                y = ((1.0 - rho) * y
                     + rho * (h_a * (total_t - s_t) + h_b * (total_a - s_a)))
            out[j] = y
        return out

    def second_order_terms(self, tree, anchors) -> SecondOrderTerms:
        """Return the second-order terms of each squared distance on a sample.

        The squared distance from ``tree`` to anchor j on a sample is a
        smooth function of sample means.  Its second-order term is
        (1/2) zeta^T E_j zeta, with zeta and E_j as
        :class:`SecondOrderTerms` gives them.  With w = 1 - rho, a the mean
        of a second derivative of J_q in ln x, beta the mean of a slope and
        H2 the second derivatives of the rate term at the two values of S,

            E[u_T, u_T] = w (a_TT + beta_T) + rho S_T^2 H2_aa,
            E[u_A, u_A] = w (a_AA + beta_A) + rho S_A^2 H2_bb,
            E[u_T, u_A] = w a_TA + rho S_T S_A H2_ab,
            E[u_T, dg_T] = E[u_A, dg_A] = -w,

        and zero elsewhere (docs/theory/algebra/
        estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
        section 3h).  The derivation takes the means over all quartets.  This
        function takes them over the sample, so the result is a plug-in
        estimate.  A tree with S = 0 has u = 0, so its rows of ``values`` are
        zero.

        Parameters
        ----------
        tree : HifukuTree
            The tree, with ``global_leaf_indices`` set.
        anchors : sequence of HifukuTree
            The anchor trees, with ``global_leaf_indices`` set.

        Returns
        -------
        SecondOrderTerms

        Raises
        ------
        ValueError
            If the metric has no fixed sample, or if the sample is empty.
        """
        if self.sample is None:
            raise ValueError("second_order_terms needs a metric with a fixed "
                             "sample; use with_sample first")
        quartets = self.sample.quartets
        if quartets.shape[0] == 0:
            raise ValueError("second_order_terms needs a sample with at least "
                             "one quartet")

        def parts(t):
            topology, central, pendant = quartet_columns(t, quartets)
            total = central + pendant
            s = float(_mean_total_length(central, pendant))
            relative = total / s - 1.0 if s > 0.0 else np.zeros_like(total)
            return (topology, _scaled_lengths(central, pendant, float(self.k)),
                    s, relative)

        n = len(anchors)
        size = 1 + 3 * n
        values = np.zeros((size, quartets.shape[0]), dtype=np.float64)
        forms = np.zeros((n, size, size), dtype=np.float64)
        top_t, x_t, s_t, rel_t = parts(tree)
        values[0] = rel_t
        rho = float(self.rho)
        w = 1.0 - rho
        for j, anchor in enumerate(anchors):
            top_a, x_a, s_a, rel_a = parts(anchor)
            g_t, g_a, h_tt, h_aa, h_ta = _divergence_curvatures(top_t, x_t,
                                                                top_a, x_a)
            u_a, dg_t, dg_a = 1 + j, 1 + n + j, 1 + 2 * n + j
            values[u_a] = rel_a
            values[dg_t] = g_t
            values[dg_a] = g_a
            r_aa, r_ab, r_bb = _rate_curvatures(s_t, s_a)
            form = forms[j]
            form[0, 0] = (w * (float(np.mean(h_tt)) + float(np.mean(g_t)))
                          + rho * s_t * s_t * r_aa)
            form[u_a, u_a] = (w * (float(np.mean(h_aa)) + float(np.mean(g_a)))
                              + rho * s_a * s_a * r_bb)
            form[0, u_a] = form[u_a, 0] = (w * float(np.mean(h_ta))
                                           + rho * s_t * s_a * r_ab)
            form[0, dg_t] = form[dg_t, 0] = -w
            form[u_a, dg_a] = form[dg_a, u_a] = -w
        return SecondOrderTerms(values=values, forms=forms)

    def pair_distances(self, trees, pairs) -> np.ndarray:
        """Return the distances of the listed pairs of trees on the fixed sample.

        The function reads the columns of each tree once.  The pairs then run
        in parallel, and each pair costs N divergences.  Entry p is the value
        of ``distance(trees[i], trees[j])`` for ``(i, j) = pairs[p]``, bit for
        bit.  The function does not compute the quality.

        Parameters
        ----------
        trees : sequence of HifukuTree
            The trees, with ``global_leaf_indices`` set.  Each tree must hold
            every taxon of the sample.
        pairs : array_like of int
            Shape (P, 2).  Each row holds two positions in ``trees``.

        Returns
        -------
        np.ndarray
            float64, shape (P,).

        Raises
        ------
        ValueError
            If the metric has no fixed sample, if the sample is empty, or if
            a position is out of range.
        """
        return self.pair_distance_function(trees)(pairs)

    def pair_distance_function(self, trees):
        """Return a function that gives the distances of listed pairs of trees.

        This function reads the columns of each tree once, when you call
        it.  The function that it returns then uses these columns again at
        each call.  Each pair costs N divergences, and the pairs run in
        parallel.  Use this function when you get the distances of one set
        of trees in more than one part, for example in blocks of rows.

        Parameters
        ----------
        trees : sequence of HifukuTree
            The trees, with ``global_leaf_indices`` set.  Each tree must hold
            every taxon of the sample.

        Returns
        -------
        callable
            A function of ``pairs``, an array_like of int with shape (P, 2),
            where each row holds two positions in ``trees``.  The function
            returns a float64 array with shape (P,).  Entry p is the value
            of ``distance(trees[i], trees[j])`` for ``(i, j) = pairs[p]``,
            bit for bit.  The function raises ValueError if a position is
            out of range.

        Raises
        ------
        ValueError
            If the metric has no fixed sample, or if the sample is empty.
        """
        if self.sample is None:
            raise ValueError("pair_distances needs a metric with a fixed "
                             "sample; use with_sample first")
        quartets = self.sample.quartets
        if quartets.shape[0] == 0:
            raise ValueError("pair_distances needs a sample with at least one "
                             "quartet")
        trees = list(trees)
        n = len(trees)
        top = np.empty((n, quartets.shape[0]), dtype=np.int8)
        other = np.empty((n, quartets.shape[0]), dtype=np.float64)
        s = np.empty(n, dtype=np.float64)
        for row, tree in enumerate(trees):
            top[row], x, s[row] = self._tree_terms(tree, quartets)
            _other_probabilities(x, other[row])
        rho = float(self.rho)

        def distances(pairs) -> np.ndarray:
            index = np.ascontiguousarray(pairs, dtype=np.int64).reshape(-1, 2)
            if index.size and (index.min() < 0 or index.max() >= n):
                raise ValueError(f"a pair names a tree outside the {n} "
                                 f"trees given")
            out = np.empty(index.shape[0], dtype=np.float64)
            _pair_distances_kernel(top, other, s, index, rho, out)
            return out

        return distances

    def terms(self, t1, t2) -> QuartetTerms | None:
        """Return the parts of the distance of two trees, or None when the
        sample is empty."""
        parts = self._shape_and_rate(t1, t2)
        if parts is None:
            return None
        shape, rate, columns = parts
        return QuartetTerms(shape, rate, unrelated_baseline(columns[3], columns[5]))

    def assess(self, t1, t2, delta: float = QUARTET_QUALITY_DELTA) -> "QuartetAssessment":
        """Return the distance, the quality and the quality floor of a pair.

        The function reads the quartet columns of the two trees once.  It
        computes the distance and the quality as a call does, and the floor
        with :func:`quality_floor` from the same columns and the same E0.
        The pair passes when its quality is above the floor.  When the
        sample is empty, the result is (NaN, 0.0, inf).

        Parameters
        ----------
        t1, t2 : HifukuTree
            The two trees.
        delta : float
            The false-pass level of the floor.

        Returns
        -------
        QuartetAssessment
        """
        parts = self._shape_and_rate(t1, t2)
        if parts is None:
            return QuartetAssessment(float("nan"), 0.0, math.inf)
        shape, rate, (quartets, n_taxa, top1, x1, top2, x2) = parts
        baseline = unrelated_baseline(x1, x2)
        distance, quality = self._distance_and_quality(QuartetTerms(shape, rate, baseline))
        floor = quality_floor(quartets, n_taxa, top1, x1, top2, x2, baseline, delta)
        return QuartetAssessment(distance, quality, floor)

    def _distance_and_quality(self, terms: QuartetTerms) -> tuple[float, float]:
        squared = (1.0 - self.rho) * terms.shape + self.rho * terms.rate
        if terms.baseline == 0.0:
            quality = 1.0
        else:
            quality = min(1.0, max(0.0, 1.0 - terms.shape / terms.baseline))
        return math.sqrt(squared), quality

    def distance(self, t1, t2) -> float:
        """Return the distance d of two trees without the quality.

        The value is the distance that a call gives.  The function does not
        compute the baseline E0, whose cost can be in proportion to N^2, so
        it is the faster form when the quality is not necessary.  It returns
        NaN when the sample is empty.
        """
        parts = self._shape_and_rate(t1, t2)
        if parts is None:
            return float("nan")
        return math.sqrt((1.0 - self.rho) * parts[0] + self.rho * parts[1])

    def __call__(self, t1, t2) -> tuple[float, float]:
        terms = self.terms(t1, t2)
        if terms is None:
            return float("nan"), 0.0
        return self._distance_and_quality(terms)
