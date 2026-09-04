"""
Neighbor-joining anchor tree computation.

Computes a corrected pairwise distance matrix from a compressed alignment, then
joins neighbors to produce a HifukuTree restricted to the global taxon
namespace.

Distance corrections
--------------------
DNA: Jukes-Cantor (1969) single-parameter correction applied to the observed
    p-distance (fraction of differing unambiguous sites):

        d = -(3/4) * ln(1 - (4/3) * p)

    Saturates when p >= 3/4; those pairs are capped at _SATURATED_DIST.
    Ref: jukes1969.

Protein: Kimura (1983) single-parameter correction:

        d = -ln(1 - p - 0.2 * p^2)

    Saturates when 1 - p - 0.2*p^2 <= 0; those pairs are capped.
    Ref: kimura1983.

Both corrections are analytic single-parameter formulas appropriate for NJ
anchor seeds, which need only reliable relative distances, not a model-based
ML pairwise distance.

Negative branch lengths (an artifact of the NJ algorithm on non-tree-metric
input) are clamped to zero before the tree is returned.

``_neighbor_join`` builds the tree.  It is a function of the labels and the
distance matrix alone, so two runs on one alignment give one tree.  The anchor
trees fix the chart, and a chart that moves between runs makes two surveys
impossible to compare.

Ref: saitou1987nj (neighbor-joining algorithm).
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import numpy as np

from hifuku.constants import _SATURATED_DIST
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree


class SaturatedDistanceWarning(UserWarning):
    """A pair of sequences is too divergent for the correction to invert.

    Both corrections take a logarithm of a term that falls to zero as the
    observed difference grows.  Past that point the correction has no value to
    return, and the pair is capped at ``_SATURATED_DIST``.  The capped distance
    is finite and neighbor joining proceeds, but it is a floor on that pair's
    divergence rather than a measurement of it.

    A category of its own, because a caller has to be able to answer this
    warning without silencing every other ``UserWarning`` the run might raise.
    A caller who knows an alignment holds such pairs wants to quiet this one
    warning alone.

    This is saturation of the sequence distance, and it says nothing about
    whether the tree metric has lost resolution.  The metric reports that
    separately as ``B_frac``, the fraction of split length two trees hold in
    common, which chart selection rejects an anchor pair below.  A marker whose
    alignment carries saturated pairs can still give a tree the metric reads
    with room to spare, and the two readings have to be quoted separately.
    """

if TYPE_CHECKING:
    from hifuku.alignment import Alignment


# Large finite distance substituted when the correction formula saturates.

# DNA: 4-bit state encoding (Ref: ayres2019beagle3).
# A=1, C=2, G=4, T=8. Unambiguous iff exactly one bit is set.
_DNA_UNAMBIG: frozenset[int] = frozenset({1, 2, 4, 8})

# AA: 0-based 20-state encoding. Codes 0..19 are unambiguous; 20 = gap/X.
_AA_AMBIG_CODE: int = 20


# ---------------------------------------------------------------------------
# Pairwise p-distance

def _p_distances(alignment: "Alignment") -> np.ndarray:
    """
    Return the n_local x n_local matrix of observed p-distances.

    Each entry p[i,j] = n_diff / n_comparable, where n_comparable counts sites
    at which both taxa carry an unambiguous state (not gap, not ambiguity code).
    Pairs with no comparable sites receive p = 0.75 (DNA) or 1.0 (AA), placing
    them in the saturated regime of the downstream correction formula.
    """
    patterns = alignment.patterns          # (n_local, n_patterns), uint8
    weights = alignment.weights.astype(np.float64)  # (n_patterns,)
    n = patterns.shape[0]

    if alignment.seq_type == "DNA":
        # Unambiguous: exactly one bit set out of {A=1, C=2, G=4, T=8}.
        unambig = (
            (patterns == 1) | (patterns == 2) |
            (patterns == 4) | (patterns == 8)
        )  # (n_local, n_patterns), bool
        sat_p = 0.75
    else:
        # AA: codes 0..19 unambiguous; 20 = gap/X/ambiguous.
        unambig = (patterns < _AA_AMBIG_CODE)  # (n_local, n_patterns), bool
        sat_p = 1.0

    p_dist = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            comp = unambig[i] & unambig[j]       # (n_patterns,)
            n_comp = float(np.dot(comp, weights))
            if n_comp == 0.0:
                p = sat_p
            else:
                diff = comp & (patterns[i] != patterns[j])
                p = float(np.dot(diff, weights)) / n_comp
            p_dist[i, j] = p_dist[j, i] = p

    return p_dist


# ---------------------------------------------------------------------------
# Distance corrections

def _jc69_correct(p_dist: np.ndarray) -> np.ndarray:
    """
    Apply the Jukes-Cantor (1969) DNA distance correction.

    d = -(3/4) * ln(1 - (4/3) * p)

    Pairs with p >= 3/4 are capped at _SATURATED_DIST with a warning.
    Ref: jukes1969.
    """
    n = p_dist.shape[0]
    d = np.zeros((n, n), dtype=np.float64)
    sat: list[tuple[int, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            p = p_dist[i, j]
            if p >= 0.75:
                d[i, j] = d[j, i] = _SATURATED_DIST
                sat.append((i, j))
            else:
                v = -(3.0 / 4.0) * math.log(1.0 - (4.0 / 3.0) * p)
                d[i, j] = d[j, i] = v

    if sat:
        warnings.warn(
            f"JC69: {len(sat)} pair(s) saturated (p >= 3/4); "
            f"capped at {_SATURATED_DIST}. First pairs: {sat[:3]}",
            SaturatedDistanceWarning,
            stacklevel=3,
        )
    return d


def _kimura83_correct(p_dist: np.ndarray) -> np.ndarray:
    """
    Apply the Kimura (1983) protein distance correction.

    d = -ln(1 - p - 0.2 * p^2)

    Pairs where 1 - p - 0.2*p^2 <= 0 are capped at _SATURATED_DIST.
    Ref: kimura1983.
    """
    n = p_dist.shape[0]
    d = np.zeros((n, n), dtype=np.float64)
    sat: list[tuple[int, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            p = p_dist[i, j]
            arg = 1.0 - p - 0.2 * p * p
            if arg <= 0.0:
                d[i, j] = d[j, i] = _SATURATED_DIST
                sat.append((i, j))
            else:
                d[i, j] = d[j, i] = -math.log(arg)

    if sat:
        warnings.warn(
            f"Kimura 1983: {len(sat)} pair(s) saturated; "
            f"capped at {_SATURATED_DIST}. First pairs: {sat[:3]}",
            SaturatedDistanceWarning,
            stacklevel=3,
        )
    return d


# ---------------------------------------------------------------------------
# Neighbor joining

def _fmt(x: float) -> str:
    """Format a branch length so that a parse returns the same float."""
    return repr(float(x))


def _neighbor_join(labels: list[str], dist_matrix: np.ndarray) -> str:
    """Build a neighbor-joining tree and return it as a newick string.

    The result is a function of ``labels`` and ``dist_matrix`` alone.  Repeated
    calls give the same string, and a permutation of the input order gives the
    same string, because every choice below breaks ties on the label and every
    sum runs over a fixed order.  Determinism is a requirement, not a
    convenience: the anchor trees fix the chart, and a chart that moves between
    runs makes two surveys incomparable.

    The algorithm is the standard one.  With ``m`` active units and row sums
    ``r_i = sum_k D_ik``, join the pair that minimizes

        Q_ij = (m - 2) D_ij - r_i - r_j

    which is the pair that minimizes the total length of the resulting tree.
    The new node ``u`` gets

        L_iu = D_ij / 2 + (r_i - r_j) / (2 (m - 2)),  L_ju = D_ij - L_iu

    and the matrix reduces by ``D_uk = (D_ik + D_jk - D_ij) / 2``, which is the
    distance from ``u`` to ``k``.  Three units remain at the end and fix one
    unrooted tree.

    Ref: saitou1987nj.  Each identity is verified in
    ``docs/theory/algebra/saitou1987nj-neighbor-joining.py``.

    Parameters
    ----------
    labels : list[str]
        Taxon labels, one per row of ``dist_matrix``.
    dist_matrix : numpy.ndarray
        Square symmetric matrix of pairwise distances.

    Returns
    -------
    str
        Newick string with a bifurcating root.  The root sits at the middle of
        one edge of the unrooted tree, so the two root edges are the two halves
        of one split.
    """
    m = len(labels)
    if m < 3:
        raise ValueError(f"neighbor joining needs at least 3 taxa, got {m}")

    D = np.array(dist_matrix, dtype=np.float64, copy=True)
    # Each active unit carries its newick fragment and its canonical key.  The
    # key is the smallest label in the subtree, which orders children and breaks
    # ties without reference to the input order.
    frag = list(labels)
    key = list(labels)

    while len(frag) > 3:
        n = len(frag)
        # Sum each row from the smallest distance upward.  Sorting first makes
        # the sum a function of the multiset of distances, so a permutation of
        # the input gives the identical float, and adding small terms first
        # keeps the rounding error low.
        r = np.sort(D, axis=1).sum(axis=1)
        Q = (n - 2) * D - r[:, None] - r[None, :]
        # Search the strict upper triangle so a pair is considered once.  The
        # tie break is the first pair in canonical key order.  Ranking every
        # pair by key costs more than the join, and all but the least Q is
        # thrown away, so this ranks only the pairs that hold the least Q.
        col = np.arange(n)
        Q_upper = np.where(col[:, None] < col[None, :], Q, np.inf)
        rows, cols = np.nonzero(Q_upper == Q_upper.min())
        if len(rows) == 1:
            i, j = int(rows[0]), int(cols[0])
        else:
            i, j = min(((int(a), int(b)) for a, b in zip(rows, cols)),
                       key=lambda pair: (key[pair[0]], key[pair[1]]))

        d_ij = D[i, j]
        L_iu = d_ij / 2.0 + (r[i] - r[j]) / (2.0 * (n - 2))
        L_ju = d_ij - L_iu

        left, right = (i, L_iu), (j, L_ju)
        if key[j] < key[i]:
            left, right = right, left
        new_frag = (f"({frag[left[0]]}:{_fmt(left[1])},"
                    f"{frag[right[0]]}:{_fmt(right[1])})")
        new_key = min(key[i], key[j])

        # Distances from the new node to every remaining unit.
        d_u = (D[i, :] + D[j, :] - d_ij) / 2.0
        keep = [k for k in range(n) if k not in (i, j)]
        D_next = np.empty((len(keep) + 1, len(keep) + 1), dtype=np.float64)
        D_next[:-1, :-1] = D[np.ix_(keep, keep)]
        D_next[-1, :-1] = d_u[keep]
        D_next[:-1, -1] = d_u[keep]
        D_next[-1, -1] = 0.0

        D = D_next
        frag = [frag[k] for k in keep] + [new_frag]
        key = [key[k] for k in keep] + [new_key]

    # Three units remain around one internal node.  Their branch lengths to that
    # node follow from the three pairwise distances.
    lengths = [
        (D[0, 1] + D[0, 2] - D[1, 2]) / 2.0,
        (D[0, 1] + D[1, 2] - D[0, 2]) / 2.0,
        (D[0, 2] + D[1, 2] - D[0, 1]) / 2.0,
    ]
    a, b, c = sorted(range(3), key=lambda k: key[k])
    # Root at the middle of the edge to the last unit in key order.  The other
    # two stay joined under the internal node, which keeps the tree binary and
    # puts the root on a fixed edge.
    half = lengths[c] / 2.0
    inner = (f"({frag[a]}:{_fmt(lengths[a])},{frag[b]}:{_fmt(lengths[b])})")
    return f"({inner}:{_fmt(half)},{frag[c]}:{_fmt(half)});"


# ---------------------------------------------------------------------------
# Public API

def nj_tree(alignment: "Alignment", taxon_table: TaxonTable) -> HifukuTree:
    """
    Compute a neighbor-joining anchor tree from a compressed alignment.

    The NJ algorithm runs on all of the alignment's local taxa. The returned
    HifukuTree is restricted to the taxa currently in *taxon_table*, so the
    caller controls the effective namespace by pre-populating *taxon_table*.

    Negative branch lengths produced by the NJ algorithm (a known artifact
    on non-tree-metric distance matrices) are clamped to zero.

    Parameters
    ----------
    alignment :
        Compressed alignment (DNA or AA) produced by ``load_alignment``.
    taxon_table :
        Shared global TaxonTable.  Leaf taxa from the NJ tree that are in
        this table are kept; the rest are pruned.  Any kept taxa not already
        in the table are registered via ``require``.

    Returns
    -------
    HifukuTree
        NJ tree restricted to *taxon_table*, with ``global_leaf_indices`` set.

    Notes
    -----
    Distance model (per seq_type):

    - ``'DNA'``: Jukes-Cantor 1969 correction, d = -(3/4) ln(1-(4/3)p).
      Ref: jukes1969.
    - ``'AA'``: Kimura 1983 correction, d = -ln(1-p-0.2p^2).
      Ref: kimura1983.

    Saturated pairs are capped at a large finite distance; see _SATURATED_DIST.

    Neighbor-joining: Ref: saitou1987nj.
    """
    labels = alignment.index.labels
    if len(labels) < 3:
        raise ValueError(
            f"Alignment has only {len(labels)} taxa; NJ requires at least 3."
        )

    # Build the corrected pairwise distance matrix.
    p_dist = _p_distances(alignment)
    if alignment.seq_type == "DNA":
        d_corr = _jc69_correct(p_dist)
    else:
        d_corr = _kimura83_correct(p_dist)

    # Run neighbor joining and parse the newick into a temporary local
    # TaxonTable, so that pruned taxa never reach the global namespace.
    newick = _neighbor_join(list(labels), d_corr)
    local_tt = TaxonTable()
    tree = read_tree(newick, local_tt, from_string=True)

    # Clamp negative branch lengths (NJ artifact on non-tree-metric input).
    neg_mask = tree.edge_len < 0.0
    if np.any(neg_mask):
        tree.edge_len[neg_mask] = 0.0

    # Restrict to the labels currently in the caller's taxon_table (the
    # shared global namespace).  Using a local_tt above avoids accidentally
    # registering pruned taxa into the global namespace.
    ns_set = set(taxon_table.labels)
    keep = [lbl for lbl in tree.leaf_labels if lbl in ns_set]
    if len(keep) < 3:
        raise ValueError(
            f"Fewer than 3 NJ tree taxa are in the global namespace "
            f"({len(keep)} kept from {tree.n_leaves} in the tree)."
        )
    result = tree if len(keep) == tree.n_leaves else tree.restrict(keep)

    # Register kept taxa into the global namespace and set global_leaf_indices.
    for lbl in result.leaf_labels:
        taxon_table.require(lbl)
    glidx = np.full(result.n_nodes, -1, dtype=np.int32)
    for i in range(result.n_leaves):
        glidx[i] = taxon_table.index_of(result.names[i])
    result.global_leaf_indices = glidx

    return result
