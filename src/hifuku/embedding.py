"""
Restriction-invariant, label-aware tree embedding and collective variable.

Each tree is embedded as a flat vector of leaf-pair distances indexed in the
global taxon namespace. Two variants are stored:
  coords  — patristic (branch-length sum on path between leaf pair)
  topo    — topological (edge count on path between leaf pair)

Both use the global-namespace upper-triangle index so that embeddings from
trees on different subsets of taxa can be compared coordinate-wise (masked
Euclidean distance ignoring NaN pairs).

Restriction-invariance
----------------------
The patristic distance between two leaves is the sum of edge lengths on the
unique path between them in the unrooted tree. The restrict() operation
(tree_io.py) collapses degree-2 internal nodes by summing adjacent edge
lengths; this preserves all inter-leaf path lengths. Therefore
embed(restrict(tree, subset))[i,j] == embed(tree)[i,j] for any pair (i,j)
both present in subset. The topological distance is similarly invariant
because degree-2 node collapse replaces two edges with one of the same
hop-count (one hop collapsed to one hop via the summed edge).

Label-awareness
---------------
The embedding vector is computed from named leaf positions, not abstract
node indices. Relabeling two leaves (permuting their names while keeping
the topology and branch lengths fixed) changes the inter-leaf distances
assigned to their respective global-namespace slots.

Ref: billera2001bhv (BHV tree space; patristic distance as embedding).
Ref: robinson1981rf (topological distance between trees).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree


# ---------------------------------------------------------------------------
# Flat upper-triangle index helper

def _pair_idx(i: int, j: int, n: int) -> int:
    """
    Flat upper-triangle index for pair (i, j) with i < j in an n×n matrix.

    Pairs are ordered (0,1),(0,2),...,(0,n-1),(1,2),...,(n-2,n-1).
    Total pairs: n*(n-1)//2.
    """
    return i * (n - 1) - i * (i - 1) // 2 + (j - i - 1)


def n_pairs(n: int) -> int:
    """Number of unordered pairs from n elements."""
    return n * (n - 1) // 2


# ---------------------------------------------------------------------------
# Depth arrays

def _node_depths(tree: HifukuTree):
    """
    Compute cumulative distance (patristic and topological) from each node
    to the root along the parent path.

    Uses the quarimo node ordering (D-006):
      - Root (n_nodes-1): depth 0 by definition.
      - Internal non-root nodes (n_leaves..n_nodes-2): DFS pre-order guarantees
        parent[k] < k, so processing forward fills depths in a single pass.
      - Leaves (0..n_leaves-1): processed last; their parents are internals.

    Returns (depth_p, depth_t):
      depth_p  float64 (n_nodes,) — patristic depth
      depth_t  int32   (n_nodes,) — edge-count depth
    """
    n = tree.n_nodes
    depth_p = np.zeros(n, dtype=np.float64)  # root depth = 0
    depth_t = np.zeros(n, dtype=np.int32)

    # Internal non-root nodes: parent has smaller index (D-006 DFS pre-order)
    for k in range(tree.n_leaves, n - 1):
        p = int(tree.parent[k])
        depth_p[k] = depth_p[p] + float(tree.edge_len[k])
        depth_t[k] = depth_t[p] + 1

    # Leaves: their parents are already filled above
    for k in range(tree.n_leaves):
        p = int(tree.parent[k])
        depth_p[k] = depth_p[p] + float(tree.edge_len[k])
        depth_t[k] = depth_t[p] + 1

    return depth_p, depth_t


def _find_lca(parent: np.ndarray, i: int, j: int) -> int:
    """
    Find the lowest common ancestor of nodes i and j using parent pointers.

    Walks both paths to the root (parent == -1), marking ancestors of i,
    then finding the first ancestor of j in that set.

    Ref: billera2001bhv (LCA as midpoint of BHV path).
    """
    ancestors_i: set[int] = set()
    k = i
    while k != -1:
        ancestors_i.add(k)
        k = int(parent[k])
    k = j
    while k not in ancestors_i:
        k = int(parent[k])
    return k


# ---------------------------------------------------------------------------
# Embedding dataclass

@dataclass
class TreeEmbedding:
    """
    Flat global-namespace embedding of a tree.

    Pairs are indexed in upper-triangle order over the global taxon namespace:
    ``coords[_pair_idx(i, j, n_global)]`` is the distance between global taxa
    ``i`` and ``j`` (with ``i < j``). Pairs where either taxon is absent from
    the tree are NaN.

    Attributes
    ----------
    coords : np.ndarray
        float64, shape (n_global*(n_global-1)//2,). Patristic (branch-length
        sum) leaf-pair distances in global-namespace upper-triangle order.
    topo : np.ndarray
        float64, same shape. Topological (edge-count) leaf-pair distances;
        same NaN convention as coords.
    n_global : int
        Size of the global taxon namespace.

    Notes
    -----
    - Ref: billera2001bhv (BHV tree space; patristic distance as embedding).
    - Ref: robinson1981rf (topological distance between trees).
    """
    coords: np.ndarray
    topo: np.ndarray
    n_global: int


# ---------------------------------------------------------------------------
# Public functions

def embed(tree: HifukuTree, taxon_table: TaxonTable) -> TreeEmbedding:
    """
    Compute the restriction-invariant, label-aware embedding of *tree*.

    Global taxon pairs where at least one taxon is absent from *tree* are
    set to NaN. The embedding is indexed by global taxon index, not by
    tree-local leaf order, ensuring label-awareness and allowing masked
    comparison between trees with different taxon subsets.

    Parameters
    ----------
    tree         : HifukuTree (unrooted binary, quarimo D-006 layout)
    taxon_table  : TaxonTable — the global taxon namespace

    Returns
    -------
    TreeEmbedding with coords (patristic) and topo (edge-count) vectors.

    Notes
    -----
    - Ref: billera2001bhv (BHV patristic embedding).
    - Ref: robinson1981rf (topological distance component).
    """
    n_global = taxon_table.n_taxa
    np_total = n_pairs(n_global)

    coords = np.full(np_total, np.nan, dtype=np.float64)
    topo = np.full(np_total, np.nan, dtype=np.float64)

    # Map global taxon index → tree leaf index (-1 if absent)
    global_to_leaf: dict[int, int] = {}
    for leaf_idx in range(tree.n_leaves):
        name = tree.names[leaf_idx]
        if name in taxon_table:
            gi = taxon_table.index_of(name)
            global_to_leaf[gi] = leaf_idx

    if len(global_to_leaf) < 2:
        return TreeEmbedding(coords=coords, topo=topo, n_global=n_global)

    depth_p, depth_t = _node_depths(tree)

    present = sorted(global_to_leaf.keys())
    for idx_a, gi in enumerate(present):
        for gj in present[idx_a + 1:]:
            li = global_to_leaf[gi]
            lj = global_to_leaf[gj]
            lca = _find_lca(tree.parent, li, lj)
            d_p = depth_p[li] + depth_p[lj] - 2.0 * depth_p[lca]
            d_t = float(depth_t[li] + depth_t[lj] - 2 * depth_t[lca])
            flat = _pair_idx(gi, gj, n_global)
            coords[flat] = d_p
            topo[flat] = d_t

    return TreeEmbedding(coords=coords, topo=topo, n_global=n_global)


def masked_distance(emb1: TreeEmbedding, emb2: TreeEmbedding) -> float:
    """
    Euclidean distance between two embeddings over co-observed coordinates.

    Only dimensions where both embeddings are non-NaN contribute. The result
    is the square root of the sum of squared differences over those dimensions.

    Parameters
    ----------
    emb1 : TreeEmbedding
    emb2 : TreeEmbedding
        Both must have the same ``n_global``; obtain via :func:`embed`.

    Returns
    -------
    float
        Masked Euclidean distance ≥ 0.

    Raises
    ------
    ValueError
        If ``emb1.n_global != emb2.n_global`` or if no co-observed
        coordinates exist.

    Notes
    -----
    - Ref: billera2001bhv (geodesic / Euclidean comparison in tree space).
    """
    if emb1.n_global != emb2.n_global:
        raise ValueError(
            f"Embedding size mismatch: {emb1.n_global} vs {emb2.n_global}"
        )
    mask = ~(np.isnan(emb1.coords) | np.isnan(emb2.coords))
    if not mask.any():
        raise ValueError("No co-observed coordinates between the two embeddings")
    diff = emb1.coords[mask] - emb2.coords[mask]
    return float(np.sqrt(np.dot(diff, diff)))


def collective_variable(
    tree: HifukuTree,
    ref_emb: TreeEmbedding,
    taxon_table: TaxonTable,
) -> float:
    """
    Radial collective variable: s(T) = masked_distance(embed(T), ref_emb).

    s(T) measures how far tree T is from the reference tree in the patristic
    embedding space, restricted to taxa co-observed in both trees.

    Parameters
    ----------
    tree        : HifukuTree to evaluate
    ref_emb     : TreeEmbedding of the reference (e.g. ML) tree
    taxon_table : global TaxonTable

    Returns
    -------
    float : s(T) ≥ 0

    Notes
    -----
    - Ref: billera2001bhv (patristic distance in BHV tree space).
    """
    emb = embed(tree, taxon_table)
    return masked_distance(emb, ref_emb)
