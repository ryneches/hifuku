"""Pure Python reference of the quartet Jensen-Shannon distance.

This module is the reference for every other implementation of the quartet
distance.  The parallel numba kernels are checked against it, and the device
kernels are checked against the numba kernels.  It uses plain Python loops in
float64, with no numba and no vectorized arithmetic, so that each step can be
read and checked against its derivation.

The distance between two trees on a fixed sample Q of N quartets is

    d^2 = (1 - rho) d_shape^2 + rho H^2,
    d_shape^2 = (1/N) sum_{q in Q} JSD(pi_1(q), pi_2(q)),

with these steps for each tree:

1. The quartet column of q gives its topology, its central length c_q and its
   pendant length p_q (:func:`column`).  Derivation: docs/theory/algebra/
   estabrook1985comparison-quartet-columns.py.
2. The scaled length is x_q = k c_q / s, with s the mean total quartet
   length c_q + p_q over the sample (:func:`scaled_lengths`).  k is the scale
   constant of the framework, from its anchor trees (:func:`scale_constant`).
   Derivation: docs/theory/algebra/
   endres2003metric-tavare1986-quartet-scale-and-rate.py and
   lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py.
3. The distribution of q over its three types gives f(x_q) = 1 - (2/3) e^-x_q
   to the type of the tree and (1 - f(x_q)) / 2 to each other type
   (:func:`distribution`).  Derivation: docs/theory/algebra/
   tavare1986-quartet-resolution.py.
4. JSD is the Jensen-Shannon divergence in bits (:func:`jsd_bits`).
   Derivation: docs/theory/algebra/
   endres2003metric-lin1991divergence-quartet-jsd.py.
5. H^2 is the squared Hellinger distance between the mean quartet lengths of
   the two trees (:func:`rate_term`).

The sample is a function of the taxon set (:func:`sample`).

Ref: estabrook1985comparison (quartets and their inherited subtrees, p. 196).
Ref: tavare1986gtr (the probability of the true type of a quartet).
Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence in bits).
Ref: endres2003metric (Definition 1, the function L; the metric property).
Ref: hellinger1909begrundung (the squared Hellinger distance).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from hifuku.constants import QUARTET_N, QUARTET_RHO, QUARTET_SALT
from hifuku.precision.metric import QUARTET_X_STAR

#: The topology code of each 4-bit value that has two bits set.  Bit j stands
#: for the quartet's taxon j in ascending order (a, b, c, d).  A pair and its
#: complement name the same split, so they have the same code.
_TOPOLOGY_OF_PAIR = {
    0b0011: 0, 0b1100: 0,     # ab|cd
    0b0101: 1, 0b1010: 1,     # ac|bd
    0b1001: 2, 0b0110: 2,     # ad|bc
}

#: The topology code of a quartet whose central length is zero.
UNRESOLVED = -1


# -- the quartet column ------------------------------------------------------

def _postorder(tree) -> list:
    """Return the internal nodes of the tree, each child before its parent.

    The list includes the root, last.
    """
    out = []
    stack = [(int(tree.root), False)]
    while stack:
        v, children_done = stack.pop()
        if v < tree.n_leaves:
            continue
        if children_done:
            out.append(v)
        else:
            stack.append((v, True))
            stack.append((int(tree.right_child[v]), False))
            stack.append((int(tree.left_child[v]), False))
    return out


def column(tree, quartet) -> tuple:
    """Read the quartet tree of four taxa from a tree.

    The function gives the four leaves the bits 0b0001, 0b0010, 0b0100 and
    0b1000, in ascending order of their global indices.  Every other leaf gets
    zero.  Each internal node gets the bitwise OR of its two children.  The
    edge from a node to its parent is central when the node's value has two
    bits set, and pendant when it has one or three bits set.  The two edges at
    the root make one unrooted edge, and the function adds both of them when
    both are central.

    Parameters
    ----------
    tree : HifukuTree
        A tree with ``global_leaf_indices`` set.  A zero-length edge stands
        for a polytomy.
    quartet : sequence of int
        Four distinct global taxon indices in ascending order, (a, b, c, d).

    Returns
    -------
    topology : int
        0 for ab|cd, 1 for ac|bd, 2 for ad|bc.  The value is -1 when the
        central length is zero, because the quartet is then unresolved.
    central : float
        The sum of the lengths of the central edges.
    pendant : float
        The sum of the lengths of the pendant edges.

    Raises
    ------
    ValueError
        If the quartet does not hold four ascending indices, or if the tree
        does not hold one of its taxa.
    """
    taxa = [int(t) for t in quartet]
    if len(taxa) != 4 or any(taxa[j] >= taxa[j + 1] for j in range(3)):
        raise ValueError(
            f"a quartet must hold four ascending global indices, not {taxa}")
    g = tree.global_leaf_indices
    leaf_of = {int(g[i]): i for i in range(tree.n_leaves)}
    value = [0] * tree.n_nodes
    for j, t in enumerate(taxa):
        if t not in leaf_of:
            raise ValueError(f"the tree does not hold global taxon {t}")
        value[leaf_of[t]] = 1 << j
    for v in _postorder(tree):
        value[v] = value[int(tree.left_child[v])] | value[int(tree.right_child[v])]

    topology = UNRESOLVED
    central = 0.0
    pendant = 0.0
    for v in range(tree.n_nodes):
        if v == tree.root:
            continue
        bits = bin(value[v]).count("1")
        if bits == 2:
            central += float(tree.edge_len[v])
            topology = _TOPOLOGY_OF_PAIR[value[v]]
        elif bits == 1 or bits == 3:
            pendant += float(tree.edge_len[v])
    if central == 0.0:
        topology = UNRESOLVED
    return topology, central, pendant


# -- the scale, the distribution and the divergence ---------------------------

def _mean_total_length(central, pendant) -> float:
    """Return s = (1/N) sum_q (c_q + p_q), with the sum in sample order."""
    total = 0.0
    for c, p in zip(central, pendant):
        total += c + p
    return total / len(central)


def _mean(values) -> float:
    """Return the mean of the values, with the sum in sample order."""
    total = 0.0
    for v in values:
        total += v
    return total / len(values)


def scaled_lengths(central, pendant, k: float) -> np.ndarray:
    """Return the scaled length x_q = k (c_q / s) of each quartet.

    s is the mean total quartet length over the sample, the mean of
    c_q + p_q.  The function adds c_q + p_q in sample order, divides the sum
    by N, divides each c_q by s, and multiplies the ratio by k.  With k
    fixed, the result does not change when every edge of the tree is
    multiplied by one factor.

    A star tree has every c_q = 0 and s > 0 when its leaf edges are
    positive, so every x_q is 0 and every quartet has the uniform
    distribution.  When the internal edges shrink to zero with the leaf edges
    fixed, every x_q goes to 0, so the distance to the star tree goes to 0.
    s = 0 only when every edge of every sampled quartet is zero.  The function
    then gives x_q = 0, the uniform distribution.  No value at s = 0 is
    continuous, because x does not change along a ray of lengths that go to
    zero together, and the uniform distribution is the only distribution
    that treats the three types alike.  Derivation: docs/theory/algebra/
    lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py,
    item 7.

    Parameters
    ----------
    central : sequence of float
        The central length c_q of each quartet of the sample, N >= 1 values.
    pendant : sequence of float
        The pendant length p_q of each quartet, in the same order.
    k : float
        The scale constant of the framework, from :func:`scale_constant`.

    Returns
    -------
    np.ndarray
        float64, shape (N,).
    """
    c_values = [float(c) for c in central]
    p_values = [float(p) for p in pendant]
    if len(c_values) != len(p_values):
        raise ValueError("central and pendant must have the same length")
    s = _mean_total_length(c_values, p_values)
    out = np.zeros(len(c_values), dtype=np.float64)
    if s == 0.0:
        return out
    for q, c in enumerate(c_values):
        out[q] = float(k) * (c / s)
    return out


def scale_constant(anchor_trees, n: int = QUARTET_N,
                   salt: int = QUARTET_SALT, labels=None) -> float:
    """Return the scale constant k_F = x* r_F of a framework.

    For each anchor tree A, the function draws the sample of the taxa of A
    with :func:`sample`, reads the columns, and computes the ratio
    s_A / cbar_A.  s_A is the mean total quartet length and cbar_A is the
    mean central length over that sample.  r_F is the geometric mean of the
    ratios, computed as exp(fsum(ln r) / n_anchors).  x* is QUARTET_X_STAR.

    With this k_F, a quartet of an anchor whose central length is that
    anchor's mean central length has a scaled length near x*, where a
    relative change of length moves its distribution most.  Each ratio is a
    ratio of lengths of one anchor, so k_F does not change when one anchor is
    multiplied by a factor.  Derivation: docs/theory/algebra/
    endres2003metric-tavare1986-quartet-scale-and-rate.py, item 1.

    Parameters
    ----------
    anchor_trees : sequence of HifukuTree
        The anchor tree of each gene of the framework.
    n : int
        The sample size.
    salt : int
        The salt of the sample seed.
    labels : sequence of str, optional
        The gene label of each anchor tree.  An error message names the
        anchor by its label when the labels are given, and by its position
        when they are not.

    Returns
    -------
    float
        k_F.

    Raises
    ------
    ValueError
        If there is no anchor tree, if an anchor has fewer than four taxa, or
        if an anchor has cbar_A = 0 (every sampled quartet unresolved) or
        s_A = 0 (every sampled edge zero).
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
        taxa = [int(g) for g in tree.global_leaf_indices[:tree.n_leaves]]
        quartets = sample(taxa, n, salt)
        if len(quartets) == 0:
            raise ValueError(
                f"anchor {name} has {len(taxa)} taxa, and a quartet needs four")
        central, pendant = [], []
        for row in quartets:
            _, c, p = column(tree, row)
            central.append(c)
            pendant.append(p)
        s = _mean_total_length(central, pendant)
        cbar = _mean(central)
        if s == 0.0:
            raise ValueError(
                f"anchor {name} has every sampled edge of length zero")
        if cbar == 0.0:
            raise ValueError(
                f"anchor {name} has no resolved quartet in its sample: every "
                f"sampled central length is zero")
        logs.append(math.log(s / cbar))
    return QUARTET_X_STAR * math.exp(math.fsum(logs) / len(logs))


def distribution(topology: int, x: float) -> np.ndarray:
    """Return the distribution of one quartet over its three types.

    The type of the tree gets f(x) = 1 - (2/3) e^-x.  Each other type gets
    (1 - f(x)) / 2 = e^-x / 3.  The function computes e^-x / 3 first and
    takes f as 1 minus twice that value.  An unresolved quartet (topology -1)
    gets the uniform distribution, 1/3 for each type.

    Parameters
    ----------
    topology : int
        0, 1 or 2 as from :func:`column`, or -1 for an unresolved quartet.
    x : float
        The scaled length, x >= 0.

    Returns
    -------
    np.ndarray
        float64, shape (3,).  Entry k is the probability of type k.
    """
    if topology == UNRESOLVED:
        return np.full(3, 1.0 / 3.0)
    other = math.exp(-float(x)) / 3.0
    out = np.full(3, other)
    out[topology] = 1.0 - 2.0 * other
    return out


def _divergence_term(a: float, e: float, s: float) -> float:
    """Return a ln(2a / s), one term of L, from e = (2a - s) / s.

    The function uses a log1p(e).  When a is below about u times the other
    entry, e rounds to exactly -1 and log1p(e) is not finite.  The function
    then uses a ln(2a / s), which is the same quantity.  A term with a = 0
    is zero.
    """
    if a == 0.0:
        return 0.0
    if e == -1.0:
        return a * math.log(2.0 * a / s)
    return a * math.log1p(e)


def jsd_bits(p, q) -> float:
    """Return the Jensen-Shannon divergence of two distributions, in bits.

    The function computes JSD = sum_k L(p_k, q_k) / (2 ln 2), with
    L(p, q) = p log1p(e) + q log1p(-e) and e = (p - q) / (p + q).  This is
    equal to H((p + q) / 2) - (H(p) + H(q)) / 2, but it does not subtract
    numbers of size one to get a result of size e^2.  For two equal
    distributions every e is zero, so the result is exactly zero.  A term
    with weight zero adds zero.  When e rounds to -1 or 1, the term of the
    smaller entry is a ln(2a / (p + q)).  The result does not change when p and q
    change places.  The function clips the result at zero.
    Derivation: docs/theory/algebra/
    endres2003metric-hellinger1909begrundung-quartet-reference-forms.py.

    Parameters
    ----------
    p, q : sequence of float
        Two distributions over the same types.

    Returns
    -------
    float
        The divergence, in [0, 1].
    """
    total = 0.0
    for pk, qk in zip(p, q):
        pk = float(pk)
        qk = float(qk)
        s = pk + qk
        if s == 0.0:
            continue
        e = (pk - qk) / s
        p_term = _divergence_term(pk, e, s)
        q_term = _divergence_term(qk, -e, s)
        # One sum per type, so that jsd_bits(p, q) and jsd_bits(q, p) add
        # the same numbers in the same order.
        total += p_term + q_term
    return max(0.0, total / (2.0 * math.log(2.0)))


def rate_term(s1: float, s2: float) -> float:
    """Return the squared Hellinger distance between two exponential rates.

    s1 and s2 are the mean quartet lengths of the two trees.  The value is
    H^2 = 1 - 2 sqrt(s1 s2) / (s1 + s2), which the function computes as
    (sqrt(s1) - sqrt(s2))^2 / (s1 + s2).  The two forms are equal, and the
    second form is exactly zero when s1 = s2.  When s1 and s2 are both zero,
    the two rates are equal and the value is zero.  The function clips the
    value at one, because rounding can put it above one when one rate is
    zero.  Derivation:
    docs/theory/algebra/endres2003metric-tavare1986-quartet-scale-and-rate.py,
    section 3.

    Returns
    -------
    float
        H^2, in [0, 1].
    """
    s1 = float(s1)
    s2 = float(s2)
    total = s1 + s2
    if total == 0.0:
        return 0.0
    diff = math.sqrt(s1) - math.sqrt(s2)
    return min(1.0, diff * diff / total)


# -- the quartet sample -------------------------------------------------------

_MASK64 = (1 << 64) - 1
#: The SplitMix64 increment, 2^64 divided by the golden ratio, made odd.
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15


def _finalize64(z: int) -> int:
    """The three mixing rounds of SplitMix64 on a 64-bit word."""
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def mix64(z: int) -> int:
    """Return the SplitMix64 output for the state z.

    The function adds the SplitMix64 increment to z modulo 2^64 and applies
    the three mixing rounds.  It is the same function as
    ``hifuku.wgsl.xoroshiro._splitmix64`` and ``hifuku.tree_io.leaf_value``.
    """
    return _finalize64((int(z) + _GOLDEN_GAMMA) & _MASK64)


class SplitMix64:
    """The SplitMix64 generator.

    Each call of :meth:`next` adds the increment 0x9E3779B97F4A7C15 to the
    state modulo 2^64 and returns the three mixing rounds of the new state.
    The state update is the one of SplittableRandom with its default gamma.
    The mixing rounds are mix64variant13, which is Stafford's Mix13 variant
    of the MurmurHash3 finalizer.  SplittableRandom's own nextLong uses the
    MurmurHash3 finalizer, so its words differ from these words.

    Ref: steele2014fast (Figure 16: nextSeed, mix64variant13 and
         GOLDEN_GAMMA; Figure 17: the constructor with a given seed).
    """

    def __init__(self, seed: int):
        self.state = int(seed) & _MASK64

    def next(self) -> int:
        """Return the next 64-bit word."""
        self.state = (self.state + _GOLDEN_GAMMA) & _MASK64
        return _finalize64(self.state)


def bounded(next_word, m: int) -> int:
    """Return a uniform integer in [0, m) from a source of 64-bit words.

    The function draws a word u.  It rejects u while u >= m floor(2^64 / m),
    and then returns u mod m.  Each value in [0, m) then has the same
    probability.

    Parameters
    ----------
    next_word : callable
        Returns the next uniform 64-bit word.
    m : int
        The bound, m >= 1.
    """
    limit = m * ((1 << 64) // m)
    u = next_word()
    while u >= limit:
        u = next_word()
    return u % m


def sample_seed(taxa_global, salt: int = QUARTET_SALT) -> int:
    """Return the seed of the quartet sample of a taxon set.

    The function sets acc = mix64(salt).  For each distinct global index g in
    ascending order, it sets acc = (acc + mix64(g)) mod 2^64.  The seed is
    mix64(acc).  The seed depends only on the set of taxa and on the salt.
    """
    acc = mix64(salt)
    for g in sorted({int(t) for t in taxa_global}):
        acc = (acc + mix64(g)) & _MASK64
    return mix64(acc)


def sample(taxa_global, n: int = QUARTET_N, salt: int = QUARTET_SALT) -> np.ndarray:
    """Return the fixed quartet sample of a taxon set.

    The sample is a function of the set of taxa, n and the salt.  It does not
    depend on the order of ``taxa_global`` or on repeated indices.  The rules
    below are the contract of every implementation of the sample:

    1. The taxa are the distinct global indices in ascending order.  m is
       their count.
    2. If m < 4, the sample is empty, shape (0, 4).
    3. If C(m, 4) <= n, the sample is every quartet of the taxa, in
       lexicographic order.
    4. Otherwise, a SplitMix64 generator (:class:`SplitMix64`) starts from
       the seed of :func:`sample_seed`.  For each row, the function draws
       indices in [0, m) with :func:`bounded` until it holds four distinct
       indices.  The row is the four global indices of those taxa in
       ascending order.  A row equal to an earlier row is discarded.  The
       function keeps the rows in order of first appearance and stops at n
       rows.

    Under rule 4, sample(t, n1) is the first n1 rows of sample(t, n2) for
    n1 < n2.  That holds while C(m, 4) > n2.

    Parameters
    ----------
    taxa_global : iterable of int
        Non-negative global taxon indices.
    n : int
        The sample size.
    salt : int
        The salt of the seed.

    Returns
    -------
    np.ndarray
        int64, shape (min(n, C(m, 4)), 4).  Each row holds four global
        indices in ascending order.
    """
    taxa = sorted({int(t) for t in taxa_global})
    m = len(taxa)
    if m < 4:
        return np.empty((0, 4), dtype=np.int64)
    if math.comb(m, 4) <= n:
        return np.array(list(itertools.combinations(taxa, 4)), dtype=np.int64)
    gen = SplitMix64(sample_seed(taxa, salt))
    rows = []
    seen = set()
    while len(rows) < n:
        held = []
        while len(held) < 4:
            i = bounded(gen.next, m)
            if i not in held:
                held.append(i)
        row = tuple(sorted(taxa[i] for i in held))
        if row not in seen:
            seen.add(row)
            rows.append(row)
    return np.array(rows, dtype=np.int64).reshape(len(rows), 4)


# -- the distance ---------------------------------------------------------------

def distance(tree1, tree2, quartets, k: float, rho: float = QUARTET_RHO) -> float:
    """Return the quartet Jensen-Shannon distance between two trees.

    The function reads the column of each quartet from each tree, scales the
    central lengths of each tree with :func:`scaled_lengths`, and adds the
    divergences of the distributions in sample order.  The mean of the
    divergences is d_shape^2.  The mean quartet length of a tree is
    s = (1/N) sum_q (c_q + p_q).  It is the denominator of the scaled
    lengths, and the rate term is H^2 = rate_term(s1, s2).  The squared
    distance is d^2 = (1 - rho) d_shape^2 + rho H^2.

    Parameters
    ----------
    tree1, tree2 : HifukuTree
        Two trees that hold every taxon of the sample.
    quartets : array_like of int
        Shape (N, 4), N >= 1.  Each row holds four global indices in
        ascending order, as from :func:`sample`.
    k : float
        The scale constant of the framework, from :func:`scale_constant`.
    rho : float
        The weight of the rate term, in [0, 1].

    Returns
    -------
    float
        d = sqrt(d^2).

    Raises
    ------
    ValueError
        If the sample is empty.
    """
    rows = [[int(t) for t in row] for row in quartets]
    n = len(rows)
    if n == 0:
        raise ValueError("the quartet distance needs at least one quartet")

    parts = []
    for tree in (tree1, tree2):
        topology, central, pendant = [], [], []
        for row in rows:
            t, c, p = column(tree, row)
            topology.append(t)
            central.append(c)
            pendant.append(p)
        parts.append((topology, scaled_lengths(central, pendant, k),
                      _mean_total_length(central, pendant)))
    (top1, x1, s1), (top2, x2, s2) = parts

    shape = 0.0
    for q in range(n):
        shape += jsd_bits(distribution(top1[q], x1[q]),
                          distribution(top2[q], x2[q]))
    shape /= n
    squared = (1.0 - rho) * shape + rho * rate_term(s1, s2)
    return math.sqrt(squared)
