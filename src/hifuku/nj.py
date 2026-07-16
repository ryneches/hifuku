"""
Neighbor-joining anchor tree computation.

Computes a corrected pairwise distance matrix from a compressed alignment and
calls DendroPy's neighbor-joining implementation to produce a HifukuTree
restricted to the global taxon namespace.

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

Negative branch lengths produced by DendroPy's NJ (an artifact of the
NJ algorithm on non-tree-metric input) are clamped to zero before the tree is
returned.

Ref: saitou1987nj (neighbor-joining algorithm).
Ref: sukumaran2010dendropy (DendroPy PhylogeneticDistanceMatrix and nj_tree).
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import numpy as np
import dendropy

from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree

if TYPE_CHECKING:
    from hifuku.alignment import Alignment


# Large finite distance substituted when the correction formula saturates.
_SATURATED_DIST: float = 10.0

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
            stacklevel=3,
        )
    return d


# ---------------------------------------------------------------------------
# DendroPy PDM construction

def _build_pdm(
    labels: list[str],
    dist_matrix: np.ndarray,
) -> dendropy.PhylogeneticDistanceMatrix:
    """
    Build a DendroPy PhylogeneticDistanceMatrix from a numpy distance matrix.

    Uses compile_from_dict, which requires Taxon objects as keys in DendroPy 5.
    Ref: sukumaran2010dendropy.
    """
    ns = dendropy.TaxonNamespace(labels)
    taxa = list(ns)
    taxon_dist: dict = {ti: {tj: float(dist_matrix[i, j]) for j, tj in enumerate(taxa)}
                        for i, ti in enumerate(taxa)}
    pdm = dendropy.PhylogeneticDistanceMatrix()
    pdm.compile_from_dict(taxon_dist, ns)
    return pdm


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
    DendroPy NJ: Ref: sukumaran2010dendropy.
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

    # Run DendroPy NJ.
    pdm = _build_pdm(labels, d_corr)
    dp_tree = pdm.nj_tree()

    # Parse the DendroPy NJ Newick into a temporary local TaxonTable.
    # DendroPy 5 prepends '[&U]' (unrooted marker); tree_io silently drops it.
    newick = dp_tree.as_string(schema="newick").strip()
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
