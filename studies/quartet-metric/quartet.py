"""Quartet columns: the quartet tree of four leaves, read in one postorder pass.

A quartet column gives each of four leaves one bit and every other leaf zero.
An internal node holds the bitwise OR of its two children.  The bit count below
an edge classifies the edge:

- 2 bits: the edge is on the central path of the quartet tree.  The pair of
  bits below it names the topology.
- 1 or 3 bits: the edge is on a pendant path.
- 0 or 4 bits: the edge is not in the quartet tree.

The storage root has two children, and its two edges make one unrooted edge.
The pass classifies both edges, so a central path through the root gets the
length of both.

Topology codes refer to the four leaves in the order of the column, which is
ascending global taxon index:

- 0: ab|cd
- 1: ac|bd
- 2: ad|bc

This module is exploration code for the quartet metric study.  It is not part
of the package.
"""
from __future__ import annotations

import numba
import numpy as np

# Bit count of each 4-bit value.
_POPCOUNT4 = np.array([bin(v).count("1") for v in range(16)], dtype=np.int8)

# Topology code of each 2-bit mask.  A mask and its complement give one code.
_TOPOLOGY_OF_PAIR = np.full(16, -1, dtype=np.int8)
for _mask, _code in ((0b0011, 0), (0b1100, 0), (0b0101, 1), (0b1010, 1),
                     (0b1001, 2), (0b0110, 2)):
    _TOPOLOGY_OF_PAIR[_mask] = _code


@numba.njit(parallel=True, cache=False)
def _columns_kernel(left_child, right_child, edge_len, node_order, root,
                    n_leaves, n_nodes, column_leaves, popcount4, topology_of_pair,
                    topology_out, central_out, pendant_out, n_chunks):
    n_columns = column_leaves.shape[0]
    chunk = (n_columns + n_chunks - 1) // n_chunks
    for ci in numba.prange(n_chunks):
        value = np.zeros(n_nodes, dtype=np.uint8)
        first = ci * chunk
        last = min(first + chunk, n_columns)
        for q in range(first, last):
            for j in range(4):
                value[column_leaves[q, j]] = np.uint8(1 << j)
            for i in range(node_order.shape[0]):
                k = node_order[i]
                value[k] = value[left_child[k]] | value[right_child[k]]
            topology = -1
            central = 0.0
            pendant = 0.0
            for v in range(n_nodes):
                if v == root:
                    continue
                bits = popcount4[value[v]]
                if bits == 2:
                    central += edge_len[v]
                    topology = topology_of_pair[value[v]]
                elif bits == 1 or bits == 3:
                    pendant += edge_len[v]
            topology_out[q] = topology
            central_out[q] = central
            pendant_out[q] = pendant
            # Clear the four leaves and every internal node for the next column.
            for j in range(4):
                value[column_leaves[q, j]] = np.uint8(0)
            for i in range(node_order.shape[0]):
                value[node_order[i]] = np.uint8(0)


def local_leaves(tree, quartets_global: np.ndarray) -> np.ndarray:
    """Return the leaf node of each global taxon index in the quartets.

    The function raises KeyError when the tree does not have a taxon.
    """
    g = tree.global_leaf_indices
    node_of = {int(g[i]): i for i in range(tree.n_leaves)}
    out = np.empty(quartets_global.shape, dtype=np.int32)
    for q in range(quartets_global.shape[0]):
        for j in range(4):
            out[q, j] = node_of[int(quartets_global[q, j])]
    return out


def quartet_columns(tree, quartets_global: np.ndarray, n_chunks: int | None = None):
    """Read the quartet tree of each quartet from a tree.

    Parameters
    ----------
    tree : HifukuTree
        A tree with ``global_leaf_indices`` set.
    quartets_global : np.ndarray
        int, shape (N, 4).  Each row holds four global taxon indices in
        ascending order.
    n_chunks : int, optional
        The number of column chunks that run in parallel.  The default is
        the numba thread count.

    Returns
    -------
    topology : np.ndarray
        int8, shape (N,).  The topology code of each quartet.
    central : np.ndarray
        float64, shape (N,).  The length of the central path.
    pendant : np.ndarray
        float64, shape (N,).  The sum of the four pendant path lengths.
    """
    q = np.ascontiguousarray(quartets_global)
    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError("quartets_global must have shape (N, 4)")
    if np.any(q[:, 1:] <= q[:, :-1]):
        raise ValueError("each quartet must hold ascending global indices")
    columns = local_leaves(tree, q)
    node_order = tree.node_order
    if node_order is None:
        node_order = tree.compute_node_order()
    # The root is not in node_order.  The pass needs its value only to skip it.
    n = q.shape[0]
    topology = np.empty(n, dtype=np.int8)
    central = np.empty(n, dtype=np.float64)
    pendant = np.empty(n, dtype=np.float64)
    if n == 0:
        return topology, central, pendant
    if n_chunks is None:
        n_chunks = numba.get_num_threads()
    n_chunks = max(1, min(int(n_chunks), n))
    _columns_kernel(
        np.ascontiguousarray(tree.left_child, dtype=np.int32),
        np.ascontiguousarray(tree.right_child, dtype=np.int32),
        np.ascontiguousarray(tree.edge_len, dtype=np.float64),
        np.ascontiguousarray(node_order, dtype=np.int32),
        int(tree.root), int(tree.n_leaves), int(tree.n_nodes), columns,
        _POPCOUNT4, _TOPOLOGY_OF_PAIR, topology, central, pendant, n_chunks)
    return topology, central, pendant


# -- the distance ----------------------------------------------------------
#
# The relationships below are derived in docs/theory/algebra:
#   tavare1986-quartet-resolution.py               the mapping f
#   endres2003metric-lin1991divergence-quartet-jsd.py  the distance, its
#                                                  limits and the metric property
#   endres2003metric-lin1991divergence-quartet-quality-baseline.py
#                                                  the unrelated baseline

def resolution(x: np.ndarray) -> np.ndarray:
    """Return f(x) = 1 - (2/3) exp(-x), the probability of the asserted type.

    ``x`` is a scaled central length.  The function does not set the scale.
    The callers of this study use two forms: the count form x = c L, the
    central length times the alignment length (:func:`pair_parts` and
    ``evaluate.tree_distributions``), and the tree-scaled form x = k c / D,
    with D a mean length of the tree (``evaluate.scaled_distributions``).
    The package uses the tree-scaled form, x = k_F c / s_T, with s_T the
    mean total quartet length of the tree.  The tree-scaled length counts no
    substitutions.
    """
    return 1.0 - (2.0 / 3.0) * np.exp(-np.asarray(x, dtype=np.float64))


def distributions(topology: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Return the distribution of each quartet over its three types.

    The asserted type gets f(x).  The other two types share the rest equally.
    The result has shape (N, 3).
    """
    f = resolution(x)
    out = np.repeat(((1.0 - f) / 2.0)[:, None], 3, axis=1)
    out[np.arange(len(f)), topology.astype(np.int64)] = f
    return out


def _entropy_bits(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, p * np.log2(p), 0.0)
    return -terms.sum(axis=-1)


def jsd_bits(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return the Jensen-Shannon divergence of each row pair, in bits."""
    m = 0.5 * (p + q)
    out = _entropy_bits(m) - 0.5 * (_entropy_bits(p) + _entropy_bits(q))
    return np.maximum(out, 0.0)


def unrelated_baseline(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Return the expected JSD of each quartet when the types are unrelated.

    The second tree's type is uniform and independent of the first.  One type
    in three agrees.
    """
    zero = np.zeros(len(x1), dtype=np.int8)
    one = np.ones(len(x1), dtype=np.int8)
    p = distributions(zero, x1)
    same = jsd_bits(p, distributions(zero, x2))
    other = jsd_bits(p, distributions(one, x2))
    return (same + 2.0 * other) / 3.0


def pair_parts(columns1, length1: float, columns2, length2: float):
    """Return the per-quartet JSD and its unrelated baseline for one tree pair.

    ``columns1`` and ``columns2`` are the results of :func:`quartet_columns`
    for the same quartets.  ``length1`` and ``length2`` are the alignment
    lengths of the genes of the two trees.
    """
    t1, c1, _ = columns1
    t2, c2, _ = columns2
    x1 = c1 * float(length1)
    x2 = c2 * float(length2)
    jsd = jsd_bits(distributions(t1, x1), distributions(t2, x2))
    return jsd, unrelated_baseline(x1, x2)


def distance_and_quality(jsd: np.ndarray, baseline: np.ndarray):
    """Return (d, quality) from the per-quartet JSD and its baseline.

    d is the root mean JSD.  Quality is 1 minus the ratio of the summed JSD to
    the summed baseline, clipped to [0, 1].  The baseline sums to zero only
    when both trees leave every sampled quartet unresolved, as two star trees
    do.  The trees are then identical on the sample, and the quality is 1.
    """
    d = float(np.sqrt(np.mean(jsd))) if len(jsd) else 0.0
    total = float(np.sum(baseline))
    if total <= 0.0:
        return d, 1.0
    return d, float(min(1.0, max(0.0, 1.0 - float(np.sum(jsd)) / total)))


# -- the quartet sample ----------------------------------------------------

_MASK64 = (1 << 64) - 1


def _mix64(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def sample_seed(taxa_global, salt: int = 0) -> int:
    """Return the seed of the sample for a taxon set.

    The seed depends only on the set and the salt, so the same set always gets
    the same sample.
    """
    acc = _mix64(int(salt))
    for g in sorted(int(t) for t in taxa_global):
        acc = (acc + _mix64(g)) & _MASK64
    return _mix64(acc)


def sample_quartets(taxa_global, n: int, salt: int = 0) -> np.ndarray:
    """Return a fixed sample of distinct quartets from a taxon set.

    When the set holds at most ``n`` quartets, the function returns all of
    them.  Otherwise it draws ``n`` distinct quartets with a generator seeded
    by :func:`sample_seed`.  Each row holds four global indices in ascending
    order.  The rows are in ascending order.
    """
    taxa = np.array(sorted(int(t) for t in set(int(t) for t in taxa_global)),
                    dtype=np.int64)
    m = len(taxa)
    if m < 4:
        return np.empty((0, 4), dtype=np.int64)
    total = m * (m - 1) * (m - 2) * (m - 3) // 24
    if total <= n:
        import itertools
        return np.array(list(itertools.combinations(taxa.tolist(), 4)),
                        dtype=np.int64)
    rng = np.random.default_rng(sample_seed(taxa, salt))
    chosen = set()
    while len(chosen) < n:
        need = n - len(chosen)
        draws = np.sort(np.stack(
            [rng.choice(m, size=4, replace=False) for _ in range(need)]), axis=1)
        for row in draws:
            chosen.add(tuple(int(v) for v in row))
    rows = np.array(sorted(chosen), dtype=np.int64)
    return taxa[rows]


# -- a TreeMetric-shaped callable -------------------------------------------

class QuartetJSMetric:
    """The quartet Jensen-Shannon distance, in the shape of ``TreeMetric``.

    Calling the metric with two trees returns (distance, quality).  The two
    trees are compared on a fixed sample of quartets from the taxa they share.

    Parameters
    ----------
    alignment_length : callable
        Returns the alignment length of a tree's gene.
    n_quartets : int
        The sample size.
    salt : int
        Mixed into the sample seed.
    """

    def __init__(self, alignment_length, n_quartets: int = 4096, salt: int = 0):
        self.alignment_length = alignment_length
        self.n_quartets = int(n_quartets)
        self.salt = int(salt)

    def quartets_for(self, t1, t2) -> np.ndarray:
        g1 = set(int(v) for v in t1.global_leaf_indices[:t1.n_leaves])
        g2 = set(int(v) for v in t2.global_leaf_indices[:t2.n_leaves])
        return sample_quartets(g1 & g2, self.n_quartets, self.salt)

    def on_quartets(self, t1, t2, quartets):
        """Return (distance, quality) on a given quartet sample."""
        jsd, baseline = pair_parts(
            quartet_columns(t1, quartets), self.alignment_length(t1),
            quartet_columns(t2, quartets), self.alignment_length(t2))
        return distance_and_quality(jsd, baseline)

    def __call__(self, t1, t2):
        return self.on_quartets(t1, t2, self.quartets_for(t1, t2))
