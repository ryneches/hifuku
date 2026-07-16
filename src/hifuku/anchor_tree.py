"""
Immutable reference (anchor) tree with precomputed RMQ and pairwise distances.

Provides the anchor-tree statistics needed by chain_tree.py for incremental
CV scalar updates during the GPU metadynamics loop:

  d_ref_flat   float32 (n_pairs,) — all pairwise reference distances
  R_ref        float32 (n_leaves,) — R_k = sum_{j!=k} d_ref(k,j) per leaf
  C_ref        float64 — C = sum_{i<j} d_ref(i,j)^2 (constant in CV formula)
  ref_cross    float32 (n_nodes,) — cross-subtree sum of d_ref for each node's
               two child subtrees; used to initialize ref_cross_children in
               chain_tree.py and to compute NNI delta-B on the first step.

All indices are LOCAL leaf indices (0..n_leaves-1 in the quarimo layout of the
reference tree), not global taxon indices.

The Euler tour + sparse-table RMQ functions were previously in gpu_embedding.py
(deleted in Stage 3). They live here permanently as the reference-tree structure
is the only site that needs O(1) LCA at initialization time.

Ref: bender2000lca (Euler tour + sparse table for O(1) LCA queries).
Ref: billera2001bhv (patristic distance as tree embedding coordinate).
"""
from __future__ import annotations

import math

import numpy as np
from numba import cuda

from hifuku.tree_io import HifukuTree


# ---------------------------------------------------------------------------
# Flat upper-triangle index — matches embedding.py convention

def _pair_idx(i: int, j: int, n: int) -> int:
    """Upper-triangle flat index for pair (i, j) with i < j in an n x n matrix."""
    return i * (n - 1) - i * (i - 1) // 2 + (j - i - 1)


# ---------------------------------------------------------------------------
# Depth and Euler tour helpers (copied from gpu_embedding.py; that file deleted in Stage 3)

def _compute_depth_p(tree: HifukuTree) -> np.ndarray:
    """float32 (n_nodes,): cumulative branch length from root to each node."""
    n = tree.n_nodes
    depth_p = np.zeros(n, dtype=np.float32)
    # Process internal nodes parents-before-children (reverse of post-order).
    _order = tree.node_order if tree.node_order is not None else tree.compute_node_order()
    for k in _order[::-1]:
        p = int(tree.parent[k])
        depth_p[k] = depth_p[p] + float(tree.edge_len[k])
    for k in range(tree.n_leaves):
        p = int(tree.parent[k])
        depth_p[k] = depth_p[p] + float(tree.edge_len[k])
    return depth_p


def _build_euler_rmq(
    tree: HifukuTree,
    depth_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build Euler tour first-occurrence positions and sparse-table RMQ.

    Returns
    -------
    first_euler_pos : int32 (n_leaves,) — first Euler position per local leaf
    sparse_table    : float32 (n_log, 2*n_nodes-1)
    log2_arr        : int32 (2*n_nodes,) — floor(log2(i)) for i in 1..2*n_nodes-1

    Ref: bender2000lca
    """
    n = tree.n_nodes
    tour_len = 2 * n - 1
    euler_d = np.empty(tour_len, dtype=np.float32)
    first_all = np.full(n, -1, dtype=np.int32)

    pos = 0
    stack: list[tuple[int, int]] = [(int(tree.root), 0)]
    while stack:
        node, state = stack[-1]
        lc = int(tree.left_child[node])
        if state == 0:
            euler_d[pos] = depth_p[node]
            if node < tree.n_leaves:
                first_all[node] = pos
            pos += 1
            if lc == -1:
                stack.pop()
            else:
                stack[-1] = (node, 1)
                stack.append((lc, 0))
        elif state == 1:
            euler_d[pos] = depth_p[node]
            pos += 1
            stack[-1] = (node, 2)
            stack.append((int(tree.right_child[node]), 0))
        else:
            euler_d[pos] = depth_p[node]
            pos += 1
            stack.pop()

    n_log = int(math.floor(math.log2(max(tour_len, 1)))) + 1
    sparse_table = np.empty((n_log, tour_len), dtype=np.float32)
    sparse_table[0] = euler_d
    for k in range(1, n_log):
        half = 1 << (k - 1)
        length = max(0, tour_len - (1 << k) + 1)
        if length > 0:
            np.minimum(
                sparse_table[k - 1, :length],
                sparse_table[k - 1, half : half + length],
                out=sparse_table[k, :length],
            )

    log2_arr = np.zeros(tour_len + 2, dtype=np.int32)
    for i in range(1, tour_len + 2):
        log2_arr[i] = int(math.floor(math.log2(i)))

    return first_all[: tree.n_leaves].copy(), sparse_table, log2_arr


def _lca_depth(
    i: int,
    j: int,
    first_pos: np.ndarray,
    sparse_table: np.ndarray,
    log2_arr: np.ndarray,
) -> float:
    """Patristic depth of LCA(i, j) via range-minimum query."""
    ei, ej = int(first_pos[i]), int(first_pos[j])
    if ei > ej:
        ei, ej = ej, ei
    span = ej - ei + 1
    k = int(log2_arr[span])
    half = 1 << k
    return float(min(sparse_table[k, ei], sparse_table[k, ej - half + 1]))


# ---------------------------------------------------------------------------
# Subtree leaf-set helper

def _subtree_leaves(tree: HifukuTree) -> list[list[int]]:
    """
    Bottom-up leaf-set for every node in the quarimo layout.

    Returns a list indexed by node id; each entry is the sorted list of
    LOCAL leaf indices in that node's subtree.
    """
    n = tree.n_nodes
    ls: list[list[int]] = [[] for _ in range(n)]
    for k in range(tree.n_leaves):
        ls[k] = [k]
    # Internal non-root in reversed DFS pre-order = post-order
    for k in range(n - 2, tree.n_leaves - 1, -1):
        ls[k] = ls[int(tree.left_child[k])] + ls[int(tree.right_child[k])]
    # Root
    r = tree.root
    ls[r] = ls[int(tree.left_child[r])] + ls[int(tree.right_child[r])]
    return ls


# ---------------------------------------------------------------------------
# AnchorTree

class AnchorTree:
    """
    Precomputed immutable reference tree for the scaleable GPU metadynamics kernel.

    All pairwise leaf distances are computed once at initialization via
    Euler tour + sparse-table RMQ (O(n log n) space, O(1) per query). The
    resulting statistics are uploaded to GPU global memory as read-only device
    arrays for use in the kstep kernel.

    Parameters
    ----------
    tree : HifukuTree
        Reference tree (typically the ML estimate). Must be fully binary.

    Attributes (host arrays)
    -------------------------
    n_leaves   : int
    n_nodes    : int
    n_pairs    : int — n_leaves*(n_leaves-1)//2
    leaf_names : list[str] — taxon labels in local leaf-index order
    d_ref_flat : float32 (n_pairs,) — pairwise reference distances in
                 upper-triangle row-major order (pair_idx(i,j,n_leaves))
    R_ref      : float32 (n_leaves,) — R_k = sum_{j!=k} d_ref(k,j)
    C_ref      : float — C = sum_{i<j} d_ref(i,j)^2 (constant term in CV)
    ref_cross  : float32 (n_nodes,) — for each internal node v,
                 sum_{i in left(v), j in right(v)} d_ref(i,j).
                 Leaves and root entry are 0. Copied into chain_tree
                 ref_cross_children at initialization.

    Device arrays
    -------------
    d_d_ref_flat : device float32 (n_pairs,)
    d_R_ref      : device float32 (n_leaves,)
    d_ref_cross  : device float32 (n_nodes,)
    """

    def __init__(self, tree: HifukuTree) -> None:
        self.n_leaves = tree.n_leaves
        self.n_nodes = tree.n_nodes
        self.n_pairs = tree.n_leaves * (tree.n_leaves - 1) // 2
        self.leaf_names = [tree.names[k] for k in range(tree.n_leaves)]

        n = tree.n_leaves
        depth_p = _compute_depth_p(tree)
        first_pos, sparse_table, log2_arr = _build_euler_rmq(tree, depth_p)

        # d_ref_flat: all pairwise reference distances
        d_ref = np.zeros(self.n_pairs, dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                lca_d = _lca_depth(i, j, first_pos, sparse_table, log2_arr)
                d = float(depth_p[i]) + float(depth_p[j]) - 2.0 * lca_d
                d_ref[_pair_idx(i, j, n)] = max(0.0, float(np.float32(d)))
        self.d_ref_flat = d_ref

        # R_ref: row sums from the symmetric distance matrix
        R = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                v = float(d_ref[_pair_idx(i, j, n)])
                R[i] += v
                R[j] += v
        self.R_ref = R.astype(np.float32)

        # C_ref: sum of squared reference distances
        self.C_ref = float(np.dot(d_ref.astype(np.float64), d_ref.astype(np.float64)))

        # ref_cross: cross-subtree reference distance sums per internal node
        ls = _subtree_leaves(tree)
        ref_cross = np.zeros(tree.n_nodes, dtype=np.float32)
        for v in range(tree.n_leaves, tree.n_nodes):
            lc = int(tree.left_child[v])
            rc = int(tree.right_child[v])
            total = 0.0
            for li in ls[lc]:
                for ri in ls[rc]:
                    ii, jj = (li, ri) if li < ri else (ri, li)
                    total += float(d_ref[_pair_idx(ii, jj, n)])
            ref_cross[v] = total
        self.ref_cross = ref_cross

        # Upload to device
        self.d_d_ref_flat = cuda.to_device(self.d_ref_flat)
        self.d_R_ref = cuda.to_device(self.R_ref)
        self.d_ref_cross = cuda.to_device(self.ref_cross)

    def patristic(self, i: int, j: int) -> float:
        """Reference patristic distance between local leaf indices i and j."""
        if i == j:
            return 0.0
        ii, jj = (i, j) if i < j else (j, i)
        return float(self.d_ref_flat[_pair_idx(ii, jj, self.n_leaves)])
