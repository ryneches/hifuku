"""
GPU-accelerated collective variable and full embedding via Euler tour + RMQ.

Algorithm
---------
Patristic distance between leaf pair (i, j):

    d(i, j) = depth_p[i] + depth_p[j] - 2 * depth_p[LCA(i, j)]

where depth_p[k] is the cumulative branch length from root to node k.

LCA is found in O(1) via Range Minimum Query (RMQ) on the Euler tour:
  - Euler tour: iterative DFS recording node depth each time a node is entered
    or returned from one of its children.  Length = 2*n_nodes - 1.
  - first_euler_pos[leaf]: position of the leaf's single visit in the tour.
  - LCA depth = min(euler_depth_p[first_euler_pos[i] .. first_euler_pos[j]]).
  - Sparse table allows this range minimum to be answered in O(1).

The CV kernel reduces sum (d_new - d_ref)^2 directly without materializing
the n^2 distance matrix, keeping memory O(n log n).  The embedding kernel is
a plain scatter write (no reduction needed).

Ref: bender2000lca (Euler tour + sparse table for O(1) LCA).
Ref: billera2001bhv (patristic distance as embedding coordinate).
"""
from __future__ import annotations

import math

import numba
import numpy as np
from numba import cuda

from hifuku.embedding import TreeEmbedding, _pair_idx
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree

_THREADS = 128  # must match the literal 128 in shared-memory kernels


# ---------------------------------------------------------------------------
# CPU helpers: build per-call arrays

def _compute_depth_p(tree: HifukuTree) -> np.ndarray:
    """float32 (n_nodes,): cumulative branch length from root to each node."""
    n = tree.n_nodes
    depth_p = np.zeros(n, dtype=np.float32)
    # D-006 pre-order: internal non-root nodes have parent index < their own
    for k in range(tree.n_leaves, n - 1):
        p = int(tree.parent[k])
        depth_p[k] = depth_p[p] + float(tree.edge_len[k])
    for k in range(tree.n_leaves):
        p = int(tree.parent[k])
        depth_p[k] = depth_p[p] + float(tree.edge_len[k])
    return depth_p


def _build_euler_rmq(
    tree: HifukuTree, depth_p: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build Euler tour depth array, first-occurrence positions, and sparse table.

    Returns
    -------
    euler_depth_p   : float32 (2*n_nodes-1,) - depth at each Euler position
    first_euler_pos : int32 (n_leaves,) - first Euler position per local leaf
    sparse_table    : float32 (n_log, 2*n_nodes-1) - range-min depths

    Ref: bender2000lca
    """
    n = tree.n_nodes
    tour_len = 2 * n - 1

    euler_depth_p = np.empty(tour_len, dtype=np.float32)
    first_euler_pos_all = np.full(n, -1, dtype=np.int32)

    # Iterative Euler tour: state 0=first visit, 1=after left child, 2=after right child
    pos = 0
    stack: list[tuple[int, int]] = [(int(tree.root), 0)]
    while stack:
        node, state = stack[-1]
        lc = int(tree.left_child[node])

        if state == 0:
            euler_depth_p[pos] = depth_p[node]
            if node < tree.n_leaves:
                first_euler_pos_all[node] = pos
            pos += 1
            if lc == -1:  # leaf: no children
                stack.pop()
            else:
                stack[-1] = (node, 1)
                stack.append((lc, 0))
        elif state == 1:
            euler_depth_p[pos] = depth_p[node]
            pos += 1
            rc = int(tree.right_child[node])
            stack[-1] = (node, 2)
            stack.append((rc, 0))
        else:  # state == 2: done with right child
            euler_depth_p[pos] = depth_p[node]
            pos += 1
            stack.pop()

    # Sparse table: st[k, i] = min(euler_depth_p[i .. i + 2^k - 1])
    n_log = int(math.floor(math.log2(max(tour_len, 1)))) + 1
    sparse_table = np.empty((n_log, tour_len), dtype=np.float32)
    sparse_table[0] = euler_depth_p
    for k in range(1, n_log):
        half = 1 << (k - 1)
        length = max(0, tour_len - (1 << k) + 1)
        if length > 0:
            np.minimum(
                sparse_table[k - 1, :length],
                sparse_table[k - 1, half : half + length],
                out=sparse_table[k, :length],
            )

    return euler_depth_p, first_euler_pos_all[: tree.n_leaves].copy(), sparse_table


# ---------------------------------------------------------------------------
# CUDA kernels

@cuda.jit
def _cv_rmq_kernel(
    euler_depth_p,   # float32 (tour_len,)
    first_euler_pos, # int32 (n_leaves,) indexed by local leaf idx
    log2_table,      # int32 (tour_len+2,) floor(log2(i)) for i=1..
    sparse_table,    # float32 (n_log, tour_len) row-major
    depth_p_leaves,  # float32 (n_leaves,)
    global_to_local, # int32 (n_global,) maps global taxon idx → local leaf
    pair_gi,         # int32 (n_ap,) static
    pair_gj,         # int32 (n_ap,) static
    pair_ref_d,      # float32 (n_ap,) static
    s_sq_out,        # float64 (1,) output accumulator
    n_ap,            # int
):
    """
    Reduce sum (d_new(i,j) - d_ref(i,j))^2 over all active pairs.

    Each thread handles one pair.  Block-level parallel reduction into shared
    memory; one atomic add per block to s_sq_out.

    Ref: bender2000lca (Euler tour RMQ for O(1) LCA).
    """
    shmem = cuda.shared.array(128, numba.float64)
    tx = cuda.threadIdx.x
    p = cuda.blockIdx.x * 128 + tx

    val = numba.float64(0.0)
    if p < n_ap:
        li = global_to_local[pair_gi[p]]
        lj = global_to_local[pair_gj[p]]

        ei = first_euler_pos[li]
        ej = first_euler_pos[lj]
        if ei > ej:
            ei, ej = ej, ei

        k = log2_table[ej - ei + 1]
        half = numba.int32(1) << k
        lca_d = min(sparse_table[k, ei], sparse_table[k, ej - half + 1])

        d_p = (numba.float64(depth_p_leaves[li])
               + numba.float64(depth_p_leaves[lj])
               - numba.float64(2.0) * numba.float64(lca_d))
        diff = d_p - numba.float64(pair_ref_d[p])
        val = diff * diff

    shmem[tx] = val
    cuda.syncthreads()
    stride = numba.int32(64)
    while stride >= 1:
        if tx < stride:
            shmem[tx] += shmem[tx + stride]
        cuda.syncthreads()
        stride >>= 1
    if tx == 0:
        cuda.atomic.add(s_sq_out, 0, shmem[0])


@cuda.jit
def _embed_rmq_kernel(
    euler_depth_p,   # float32 (tour_len,)
    first_euler_pos, # int32 (n_leaves,)
    log2_table,      # int32 (tour_len+2,)
    sparse_table,    # float32 (n_log, tour_len)
    depth_p_leaves,  # float32 (n_leaves,)
    global_to_local, # int32 (n_global,)
    pair_gi,         # int32 (n_ap,)
    pair_gj,         # int32 (n_ap,)
    pair_flat_idx,   # int32 (n_ap,) flat upper-triangle index in global ns
    coords_out,      # float64 (n_total_pairs,)
    n_ap,            # int
):
    """
    Scatter patristic distance for each active pair into coords_out.

    Each thread handles one pair and writes to its unique flat global index;
    no reduction or atomics needed.
    """
    p = cuda.blockIdx.x * 128 + cuda.threadIdx.x
    if p >= n_ap:
        return

    li = global_to_local[pair_gi[p]]
    lj = global_to_local[pair_gj[p]]

    ei = first_euler_pos[li]
    ej = first_euler_pos[lj]
    if ei > ej:
        ei, ej = ej, ei

    k = log2_table[ej - ei + 1]
    half = numba.int32(1) << k
    lca_d = min(sparse_table[k, ei], sparse_table[k, ej - half + 1])

    coords_out[pair_flat_idx[p]] = (
        numba.float64(depth_p_leaves[li])
        + numba.float64(depth_p_leaves[lj])
        - numba.float64(2.0) * numba.float64(lca_d)
    )


# ---------------------------------------------------------------------------
# GPUTreeEmbedder

class GPUTreeEmbedder:
    """
    GPU-accelerated collective variable and patristic embedding.

    Replaces the O(n^2) Python loops in ``collective_variable()`` and
    ``embed()`` with CUDA kernels that use Euler tour + sparse table RMQ
    for O(1) LCA queries.  The CV kernel reduces directly to a scalar
    without materializing the n^2 distance matrix.

    Parameters
    ----------
    ref_emb     : TreeEmbedding of the reference (ML) tree
    taxon_table : global TaxonTable
    sample_tree : any HifukuTree with the correct leaf set; used to build
                  the static active-pair list and allocate device buffers.
                  The taxon set is assumed constant across all calls.

    Ref: bender2000lca (Euler tour + sparse table for O(1) LCA).
    Ref: billera2001bhv (patristic distance as tree embedding coordinate).
    """

    def __init__(
        self,
        ref_emb: TreeEmbedding,
        taxon_table: TaxonTable,
        sample_tree: HifukuTree,
    ) -> None:
        self._taxon_table = taxon_table
        n_global = taxon_table.n_taxa

        # Build active pairs: taxa present in sample_tree with non-NaN ref distance
        global_to_leaf: dict[int, int] = {}
        for leaf_idx in range(sample_tree.n_leaves):
            name = sample_tree.names[leaf_idx]
            if name in taxon_table:
                gi = taxon_table.index_of(name)
                global_to_leaf[gi] = leaf_idx

        present = sorted(global_to_leaf.keys())
        gi_list: list[int] = []
        gj_list: list[int] = []
        ref_d_list: list[float] = []
        flat_idx_list: list[int] = []

        for a, gi in enumerate(present):
            for gj in present[a + 1 :]:
                flat = _pair_idx(gi, gj, n_global)
                d_ref = float(ref_emb.coords[flat])
                if not math.isnan(d_ref):
                    gi_list.append(gi)
                    gj_list.append(gj)
                    ref_d_list.append(d_ref)
                    flat_idx_list.append(flat)

        n_ap = len(gi_list)
        self._n_ap = n_ap
        self._n_global = n_global
        self._n_leaves = sample_tree.n_leaves
        self._n_nodes = sample_tree.n_nodes

        # Static device arrays (constant across all calls)
        self._d_pair_gi = cuda.to_device(np.array(gi_list, dtype=np.int32))
        self._d_pair_gj = cuda.to_device(np.array(gj_list, dtype=np.int32))
        self._d_pair_ref = cuda.to_device(np.array(ref_d_list, dtype=np.float32))
        self._d_pair_flat = cuda.to_device(np.array(flat_idx_list, dtype=np.int32))

        # log2 lookup table: only depends on tour_len (constant for fixed n_nodes)
        tour_len = 2 * self._n_nodes - 1
        self._tour_len = tour_len
        log2_h = np.zeros(tour_len + 2, dtype=np.int32)
        for i in range(1, tour_len + 2):
            log2_h[i] = int(math.floor(math.log2(i)))
        self._d_log2_table = cuda.to_device(log2_h)

        n_log = int(math.floor(math.log2(max(tour_len, 1)))) + 1
        self._n_log = n_log

        # Per-call device buffers (allocated once, overwritten each call)
        self._d_euler_depth = cuda.device_array(tour_len, dtype=np.float32)
        self._d_first_euler = cuda.device_array(self._n_leaves, dtype=np.int32)
        self._d_sparse_table = cuda.device_array((n_log, tour_len), dtype=np.float32)
        self._d_depth_leaves = cuda.device_array(self._n_leaves, dtype=np.float32)
        self._d_global_to_local = cuda.device_array(n_global, dtype=np.int32)
        self._d_s_sq = cuda.device_array(1, dtype=np.float64)

        # Output buffer for full embedding (NaN-initialized once; active pairs
        # are overwritten per call; inactive pairs remain NaN permanently)
        n_total_pairs = n_global * (n_global - 1) // 2
        self._n_total_pairs = n_total_pairs
        nan_init = np.full(n_total_pairs, np.nan, dtype=np.float64)
        self._d_coords_out = cuda.to_device(nan_init)

        self._blocks = max(1, (n_ap + _THREADS - 1) // _THREADS)
        self._stream = cuda.stream()

    # ------------------------------------------------------------------ helpers

    def _upload_tree(self, tree: HifukuTree) -> None:
        """Upload per-call tree arrays to device via this embedder's stream."""
        depth_p = _compute_depth_p(tree)
        euler_depth_p, first_euler_pos, sparse_table = _build_euler_rmq(tree, depth_p)

        global_to_local = np.full(self._n_global, -1, dtype=np.int32)
        for leaf_idx in range(tree.n_leaves):
            name = tree.names[leaf_idx]
            if name in self._taxon_table:
                gi = self._taxon_table.index_of(name)
                global_to_local[gi] = leaf_idx

        self._d_euler_depth.copy_to_device(euler_depth_p, stream=self._stream)
        self._d_first_euler.copy_to_device(first_euler_pos, stream=self._stream)
        self._d_sparse_table.copy_to_device(sparse_table, stream=self._stream)
        self._d_depth_leaves.copy_to_device(
            depth_p[: tree.n_leaves], stream=self._stream
        )
        self._d_global_to_local.copy_to_device(global_to_local, stream=self._stream)

    # ------------------------------------------------------------------ public

    def __call__(self, tree: HifukuTree) -> float:
        """
        Compute s(tree) = sqrt(sum_{active pairs} (d_new - d_ref)^2) on GPU.

        Returns 0.0 immediately when there are no active pairs.
        """
        if self._n_ap == 0:
            return 0.0

        self._upload_tree(tree)

        zeros = np.zeros(1, dtype=np.float64)
        self._d_s_sq.copy_to_device(zeros, stream=self._stream)

        _cv_rmq_kernel[self._blocks, _THREADS, self._stream](
            self._d_euler_depth,
            self._d_first_euler,
            self._d_log2_table,
            self._d_sparse_table,
            self._d_depth_leaves,
            self._d_global_to_local,
            self._d_pair_gi,
            self._d_pair_gj,
            self._d_pair_ref,
            self._d_s_sq,
            self._n_ap,
        )
        self._stream.synchronize()
        s_sq = float(self._d_s_sq.copy_to_host()[0])
        return math.sqrt(max(0.0, s_sq))

    def full_coords(self, tree: HifukuTree) -> np.ndarray:
        """
        Compute full patristic distance coords for tree on GPU.

        Returns float64 (n_total_pairs,) with NaN for pairs where either
        taxon is absent from the tree.  Matches the layout of
        ``embed(tree, taxon_table).coords``.
        """
        if self._n_ap == 0:
            return np.full(self._n_total_pairs, np.nan, dtype=np.float64)

        self._upload_tree(tree)

        _embed_rmq_kernel[self._blocks, _THREADS, self._stream](
            self._d_euler_depth,
            self._d_first_euler,
            self._d_log2_table,
            self._d_sparse_table,
            self._d_depth_leaves,
            self._d_global_to_local,
            self._d_pair_gi,
            self._d_pair_gj,
            self._d_pair_flat,
            self._d_coords_out,
            self._n_ap,
        )
        self._stream.synchronize()
        return self._d_coords_out.copy_to_host()
