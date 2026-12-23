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

from hifuku.constants import QUARTET_N, QUARTET_RHO, QUARTET_SALT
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
        a = other1[i]
        big_a = big1[i]
        row = 0.0
        for j in range(other2.shape[0]):
            b = other2[j]
            big_b = big2[j]
            low = _pair_term(a, b)
            same = _pair_term(big_a, big_b)
            same += low
            same += low
            diff = _pair_term(big_a, b)
            diff += _pair_term(a, big_b)
            diff += low
            j_same = max(0.0, same / _TWO_LN2)
            j_diff = max(0.0, diff / _TWO_LN2)
            row += weight2[j] * ((j_same + 2.0 * j_diff) / 3.0)
        rows[i] = weight1[i] * row
    total = 0.0
    for i in range(n1):
        total += rows[i]
    return total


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


@functools.lru_cache(maxsize=256)
def _sample_rows(taxa: tuple, n: int, salt: int) -> np.ndarray:
    """The reference sample of a taxon set, kept for repeated pairs."""
    rows = _reference.sample(taxa, n, salt)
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
                     n: int = QUARTET_N, salt: int = QUARTET_SALT) -> "QuartetMetric":
        """Return the metric of a framework, with k from its anchor trees.

        k is :func:`quartet_reference.scale_constant` of the anchor trees
        with the same n and salt.

        Raises
        ------
        ValueError
            For the reasons of :func:`quartet_reference.scale_constant`.
        """
        k = _reference.scale_constant(anchor_trees, n=n, salt=salt)
        return cls(k=k, rho=rho, n=n, salt=salt)

    def with_sample(self, sample: QuartetSample | None) -> "QuartetMetric":
        """Return a copy of the metric that compares trees on ``sample``."""
        return dataclasses.replace(self, sample=sample)

    def _sample_for(self, t1, t2) -> np.ndarray:
        if self.sample is not None:
            return self.sample.quartets
        g1 = t1.global_leaf_indices[:t1.n_leaves]
        g2 = t2.global_leaf_indices[:t2.n_leaves]
        shared = np.intersect1d(g1, g2)
        return _sample_rows(tuple(int(t) for t in shared), int(self.n), int(self.salt))

    def _shape_and_rate(self, t1, t2):
        """Return (d_shape^2, H^2, x1, x2), or None when the sample is empty."""
        quartets = self._sample_for(t1, t2)
        if quartets.shape[0] == 0:
            return None
        top1, c1, p1 = quartet_columns(t1, quartets)
        top2, c2, p2 = quartet_columns(t2, quartets)
        x1 = _scaled_lengths(c1, p1, float(self.k))
        x2 = _scaled_lengths(c2, p2, float(self.k))
        divergences = np.empty(quartets.shape[0], dtype=np.float64)
        _divergences_kernel(top1, x1, top2, x2, divergences)
        shape = float(_serial_mean(divergences))
        rate = _reference.rate_term(_mean_total_length(c1, p1),
                                    _mean_total_length(c2, p2))
        return shape, rate, x1, x2

    def terms(self, t1, t2) -> QuartetTerms | None:
        """Return the parts of the distance of two trees, or None when the
        sample is empty."""
        parts = self._shape_and_rate(t1, t2)
        if parts is None:
            return None
        shape, rate, x1, x2 = parts
        return QuartetTerms(shape, rate, unrelated_baseline(x1, x2))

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
        squared = (1.0 - self.rho) * terms.shape + self.rho * terms.rate
        if terms.baseline == 0.0:
            quality = 1.0
        else:
            quality = min(1.0, max(0.0, 1.0 - terms.shape / terms.baseline))
        return math.sqrt(squared), quality
