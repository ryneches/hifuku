"""
Mutable flat-packed chain trees for GPU-resident metadynamics sampling.

Each of M chains holds its own tree topology and auxiliary statistics as
parallel arrays indexed [chain, node]. Device functions (NNI, branch_slide,
branch_scale) mutate these arrays in-place from thread 0 of the kstep_kernel.

Design notes
------------
- No lazy scale_factor: branch_scale applies eagerly to edge_len, leaf_row_sum,
  subtree_depth_sum, A, B.  Branch_scale is 5% of moves; the O(n) update cost is
  acceptable at that frequency.
- ref_cross_children[m, v] = sum_{i in left(v), j in right(v)} d_ref(i,j) for
  each internal node v of chain m.  Initialized from AnchorTree.ref_cross; updated
  in O(|B|*|C|) during NNI (the only move that changes the topology).
- node_order[m, i, :] = [node, lc, rc] in post-order.  Only the [lc, rc] fields of
  dirty nodes need updating after NNI; the traversal order of rows is preserved.
- node_order_pos[m, v] = i such that node_order[m, i, 0] == v; O(1) lookup.
- MAX_LEAVES = 512 compile-time constant for cuda.local.array membership tests.

Stage 2 adds: partials, P_mat, log_scale, log_L, scratch (full n_nodes depth),
scratch_log_scale, proposal_log_L, and rollback-save arrays. The kstep_kernel
runs a full Felsenstein into scratch each step and commits on accept.
Dirty-path optimization is Stage 3 (requires per-node log_scale tracking).

Ref: SCALEABLE_SPEC.md D-A2, D-A7, D-A11.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numba
import numpy as np
from numba import cuda

from hifuku.alignment import Alignment
from hifuku.anchor_tree import AnchorTree, _pair_idx
from hifuku.pruning import _tip_partials_dna, _tip_partials_aa
from hifuku.substitution import EigenDecomp
from hifuku.tree_io import HifukuTree

# Compile-time maximum for cuda.local.array membership arrays in _compute_cross_ref.
_MAX_LEAVES: int = 512


@cuda.jit(device=True)
def _pair_idx_d(i: numba.int32, j: numba.int32, n: numba.int32) -> numba.int32:
    """Upper-triangle flat index for pair (i, j) with i < j in an n x n matrix."""
    return i * (n - 1) - i * (i - 1) // 2 + (j - i - 1)


# ---------------------------------------------------------------------------
# Host-side helpers (used only during initialization)

def _patristic(parent: np.ndarray, edge_len: np.ndarray, i: int, j: int) -> float:
    """Patristic distance between leaves i and j via parent-path walk."""
    anc: dict[int, float] = {}
    k, d = i, 0.0
    while k != -1:
        anc[k] = d
        el = float(edge_len[k])
        d += el if math.isfinite(el) else 0.0
        k = int(parent[k])
    k, d = j, 0.0
    while k not in anc:
        el = float(edge_len[k])
        d += el if math.isfinite(el) else 0.0
        k = int(parent[k])
    return anc[k] + d


def _build_node_order(tree: HifukuTree) -> tuple[np.ndarray, np.ndarray]:
    """
    Build node_order (n_internal, 3) int32 and node_order_pos (n_nodes,) int32.

    node_order[i] = [node, lc, rc] in post-order.
    For the quarimo layout (D-006), reversed pre-order of internals is post-order:
    iterate from n_nodes-2 down to n_leaves, then root (n_nodes-1).
    """
    n = tree.n_nodes
    n_internal = n - tree.n_leaves
    order = np.empty((n_internal, 3), dtype=np.int32)
    pos = np.full(n, -1, dtype=np.int32)

    idx = 0
    for k in range(n - 2, tree.n_leaves - 1, -1):
        order[idx, 0] = k
        order[idx, 1] = int(tree.left_child[k])
        order[idx, 2] = int(tree.right_child[k])
        pos[k] = idx
        idx += 1
    # Root
    r = tree.root
    order[idx, 0] = r
    order[idx, 1] = int(tree.left_child[r])
    order[idx, 2] = int(tree.right_child[r])
    pos[r] = idx
    return order, pos


def _build_subtree_stats(
    tree: HifukuTree,
    depth_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute subtree_depth_sum and subtree_leaf_cnt in one bottom-up pass.

    subtree_depth_sum[v] = sum of depth_p[leaf] for leaves in subtree(v).
    subtree_leaf_cnt[v]  = number of leaves in subtree(v).
    """
    n = tree.n_nodes
    dsum = np.zeros(n, dtype=np.float32)
    lcnt = np.zeros(n, dtype=np.int32)

    for k in range(tree.n_leaves):
        dsum[k] = float(depth_p[k])
        lcnt[k] = 1

    for k in range(n - 2, tree.n_leaves - 1, -1):
        lc = int(tree.left_child[k])
        rc = int(tree.right_child[k])
        dsum[k] = dsum[lc] + dsum[rc]
        lcnt[k] = lcnt[lc] + lcnt[rc]

    r = tree.root
    lc = int(tree.left_child[r])
    rc = int(tree.right_child[r])
    dsum[r] = dsum[lc] + dsum[rc]
    lcnt[r] = lcnt[lc] + lcnt[rc]
    return dsum, lcnt


def _build_leaf_row_sum(
    parent: np.ndarray,
    edge_len: np.ndarray,
    n_leaves: int,
) -> np.ndarray:
    """leaf_row_sum[k] = sum_{j != k} d_T(k, j), float32 (n_leaves,)."""
    lrs = np.zeros(n_leaves, dtype=np.float64)
    for i in range(n_leaves):
        for j in range(i + 1, n_leaves):
            d = _patristic(parent, edge_len, i, j)
            lrs[i] += d
            lrs[j] += d
    return lrs.astype(np.float32)


def _compute_AB(
    parent: np.ndarray,
    edge_len: np.ndarray,
    d_ref_flat: np.ndarray,
    n_leaves: int,
) -> tuple[float, float]:
    """Compute initial A = sum d_T^2 and B = sum d_T*d_ref over all leaf pairs."""
    A, B = 0.0, 0.0
    for i in range(n_leaves):
        for j in range(i + 1, n_leaves):
            d_t = _patristic(parent, edge_len, i, j)
            d_r = float(d_ref_flat[_pair_idx(i, j, n_leaves)])
            A += d_t * d_t
            B += d_t * d_r
    return A, B


def _depth_p_from_tree(tree: HifukuTree) -> np.ndarray:
    """float32 (n_nodes,): cumulative branch length from root to each node."""
    n = tree.n_nodes
    dp = np.zeros(n, dtype=np.float32)
    for k in range(tree.n_leaves, n - 1):
        p = int(tree.parent[k])
        dp[k] = dp[p] + float(tree.edge_len[k])
    for k in range(tree.n_leaves):
        p = int(tree.parent[k])
        dp[k] = dp[p] + float(tree.edge_len[k])
    return dp


# ---------------------------------------------------------------------------
# Felsenstein initialization helpers (host-side, used only during init)

def _compute_max_depth(parent: np.ndarray, n_nodes: int) -> int:
    """Max depth in edge count from root to any node."""
    depth = 0
    for k in range(n_nodes):
        j, d = k, 0
        while parent[j] != -1:
            d += 1
            j = int(parent[j])
        if d > depth:
            depth = d
    return depth


def _build_P_mat_chain(
    edge_len: np.ndarray,
    n_nodes: int,
    model: EigenDecomp,
) -> np.ndarray:
    """
    Build float32 (n_nodes, n_states, n_states) P matrices from per-node edge lengths.

    Root node (index n_nodes-1) has no parent edge; its row is left as zeros.
    Mirrors gpu_pruning._build_P_mat_batch but accepts a flat edge_len array.
    """
    n_branches = n_nodes - 1
    t_arr = edge_len[:n_branches].astype(np.float64)
    exp_lt = np.exp(model.eigvals[np.newaxis, :] * t_arr[:, np.newaxis])
    M = np.einsum("ij,bj,kj->bik", model.U, exp_lt, model.U)
    P_all = (
        model.inv_sqrt_pi[np.newaxis, :, np.newaxis]
        * M
        * model.sqrt_pi[np.newaxis, np.newaxis, :]
    )
    P_mat = np.zeros((n_nodes, model.n_states, model.n_states), dtype=np.float32)
    P_mat[:n_branches] = P_all.astype(np.float32)
    return P_mat


def _init_partials(
    tip_partials: np.ndarray,  # float32 (n_leaves, n_states, n_patterns)
    P_mat: np.ndarray,         # float32 (n_nodes, n_states, n_states)
    node_order: np.ndarray,    # int32 (n_internal, 3) — includes root as last row
    freqs: np.ndarray,         # float64 (n_states,)
    weights: np.ndarray,       # float64 (n_patterns,)
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Full Felsenstein pass to initialize internal partials.

    Returns (partials, log_scale, log_L) where:
      partials  float32 (n_nodes, n_states, n_patterns) — tip rows filled from tip_partials;
                internal rows computed by post-order traversal; root partial stored.
      log_scale float64 (n_patterns,) — cumulative per-pattern log-scale.
      log_L     float (scalar)        — weighted log-likelihood.
    """
    n_nodes = P_mat.shape[0]
    n_leaves, n_states, n_patterns = tip_partials.shape
    n_internal = node_order.shape[0]
    threshold = np.float32(1e-20)

    partials = np.zeros((n_nodes, n_states, n_patterns), dtype=np.float32)
    partials[:n_leaves] = tip_partials
    log_scale = np.zeros(n_patterns, dtype=np.float64)

    for i in range(n_internal - 1):  # non-root internals
        k, lc, rc = int(node_order[i, 0]), int(node_order[i, 1]), int(node_order[i, 2])
        pk = (P_mat[lc] @ partials[lc]) * (P_mat[rc] @ partials[rc])
        scale = pk.max(axis=0)
        nonzero = scale > threshold
        if nonzero.any():
            safe = np.where(nonzero, scale, np.float32(1.0))
            pk /= safe[np.newaxis, :]
            log_scale += np.where(nonzero, np.log(safe.astype(np.float64)), 0.0)
        partials[k] = pk

    # Root — store partial and compute log_L
    k, lc, rc = int(node_order[-1, 0]), int(node_order[-1, 1]), int(node_order[-1, 2])
    root_pk = (P_mat[lc] @ partials[lc]) * (P_mat[rc] @ partials[rc])
    partials[k] = root_pk
    site_L = freqs.astype(np.float32) @ root_pk  # (n_patterns,)
    site_logL = np.log(site_L.astype(np.float64) + 1e-300) + log_scale
    log_L = float(np.dot(weights.astype(np.float64), site_logL))

    return partials, log_scale, log_L


# ---------------------------------------------------------------------------
# ChainTrees dataclass

@dataclass
class ChainTrees:
    """
    GPU-resident state for M independent chain trees.

    All arrays are device arrays (numba DeviceNDArray).  Leaf indices match
    those of the AnchorTree used for initialization.

    Attributes
    ----------
    M            : int — number of chains
    n_nodes      : int
    n_leaves     : int
    n_internal   : int — n_nodes - n_leaves
    n_pairs      : int — n_leaves*(n_leaves-1)//2
    C_ref        : float — precomputed C = sum d_ref^2 (constant per run)
    n_states     : int — 0 if Felsenstein state not initialized
    n_patterns   : int — 0 if Felsenstein state not initialized
    scratch_depth: int — number of rows in scratch/dirty_path buffers

    Device arrays (topology / metadynamics)
    ----------------------------------------
    parent             : int32  (M, n_nodes)
    left_child         : int32  (M, n_nodes)
    right_child        : int32  (M, n_nodes)
    edge_len           : float32 (M, n_nodes)
    node_order         : int32  (M, n_internal, 3)
    node_order_pos     : int32  (M, n_nodes)
    subtree_depth_sum  : float32 (M, n_nodes)
    subtree_leaf_cnt   : int32  (M, n_nodes)
    leaf_row_sum       : float32 (M, n_leaves)
    ref_cross_children : float32 (M, n_nodes)
    A                  : float64 (M,)
    B                  : float64 (M,)
    rng_state          : uint64  (M, 2)

    Device arrays (Felsenstein — None if not initialized)
    -------------------------------------------------------
    partials    : float32 (M, n_nodes, n_states, n_patterns)
    P_mat       : float32 (M, n_nodes, n_states, n_states)
    log_scale   : float64 (M, n_patterns)
    log_L       : float64 (M,)
    scratch     : float32 (M, scratch_depth, n_states, n_patterns)
    dirty_path  : int32   (M, scratch_depth)
    dirty_depth : int32   (M,)
    """
    M: int
    n_nodes: int
    n_leaves: int
    n_internal: int
    n_pairs: int
    C_ref: float

    parent: object
    left_child: object
    right_child: object
    edge_len: object
    node_order: object
    node_order_pos: object
    subtree_depth_sum: object
    subtree_leaf_cnt: object
    leaf_row_sum: object
    ref_cross_children: object
    A: object
    B: object
    rng_state: object

    # Felsenstein state (optional; None if init_chain_trees was called without alignment/model)
    n_states: int = 0
    n_patterns: int = 0
    # Main Felsenstein arrays (committed state)
    partials: object = None        # float32 (M, n_nodes, n_states, n_patterns)
    P_mat: object = None           # float32 (M, n_nodes, n_states, n_states)
    log_scale: object = None       # float64 (M, n_patterns)
    log_L: object = None           # float64 (M,)
    # Proposal arrays (full Felsenstein into scratch each step; committed on accept)
    scratch: object = None         # float32 (M, n_nodes, n_states, n_patterns)
    scratch_log_scale: object = None  # float64 (M, n_patterns)
    proposal_log_L: object = None  # float64 (M,)
    # Rollback state (saved by thread 0 before each move; restored on reject)
    save_parent: object = None     # int32 (M, n_nodes)
    save_lc: object = None         # int32 (M, n_nodes)
    save_rc: object = None         # int32 (M, n_nodes)
    save_edge_len: object = None   # float32 (M, n_nodes)
    save_dsum: object = None       # float32 (M, n_nodes)
    save_lrs: object = None        # float32 (M, n_leaves)
    save_rcc: object = None        # float32 (M, n_nodes)
    save_AB: object = None         # float64 (M, 2)   [A, B]
    save_P_mat_row: object = None  # float32 (M, n_states, n_states)  for branch_slide


def init_chain_trees(
    trees: list[HifukuTree],
    anchor: AnchorTree,
    global_seed: int = 0,
    alignment: Alignment | None = None,
    model: EigenDecomp | None = None,
) -> ChainTrees:
    """
    Initialize M chain trees from HifukuTree objects and anchor statistics.

    All trees must have the same topology and the same local leaf-index order
    as the anchor tree (i.e., all are copies of T_ref, possibly with different
    branch lengths).

    RNG streams are seeded via numpy.random.SeedSequence for reproducibility
    across runs with the same (global_seed, M) (Ref: D-A8).

    If ``alignment`` and ``model`` are both provided, the Felsenstein arrays
    (partials, P_mat, log_scale, log_L, scratch, dirty_path, dirty_depth) are
    initialized; otherwise those fields are None (Ref: D-A7, Stage 2).

    Parameters
    ----------
    trees       : list of M HifukuTree objects (same topology, same leaf order as anchor)
    anchor      : AnchorTree from the same reference tree
    global_seed : int, reproducible seed for per-chain RNG streams
    alignment   : optional Alignment for Felsenstein initialization
    model       : optional EigenDecomp for Felsenstein initialization
    """
    M = len(trees)
    tree0 = trees[0]
    n_nodes = tree0.n_nodes
    n_leaves = tree0.n_leaves
    n_internal = n_nodes - n_leaves
    n_pairs = n_leaves * (n_leaves - 1) // 2

    # Validate leaf set matches anchor
    if n_leaves != anchor.n_leaves:
        raise ValueError(
            f"trees have {n_leaves} leaves but anchor has {anchor.n_leaves}"
        )

    # Per-chain topology arrays (float32 edge_len as required by spec)
    h_parent = np.empty((M, n_nodes), dtype=np.int32)
    h_lc = np.empty((M, n_nodes), dtype=np.int32)
    h_rc = np.empty((M, n_nodes), dtype=np.int32)
    h_edge_len = np.empty((M, n_nodes), dtype=np.float32)
    h_node_order = np.empty((M, n_internal, 3), dtype=np.int32)
    h_node_order_pos = np.empty((M, n_nodes), dtype=np.int32)
    h_dsum = np.empty((M, n_nodes), dtype=np.float32)
    h_lcnt = np.empty((M, n_nodes), dtype=np.int32)
    h_lrs = np.empty((M, n_leaves), dtype=np.float32)
    h_rcc = np.empty((M, n_nodes), dtype=np.float32)
    h_A = np.empty(M, dtype=np.float64)
    h_B = np.empty(M, dtype=np.float64)

    d_ref_flat = anchor.d_ref_flat  # host array

    for m, tree in enumerate(trees):
        # Topology
        h_parent[m] = tree.parent.astype(np.int32)
        h_lc[m] = tree.left_child.astype(np.int32)
        h_rc[m] = tree.right_child.astype(np.int32)
        h_edge_len[m] = np.where(
            np.isfinite(tree.edge_len),
            tree.edge_len.astype(np.float32),
            np.float32(0.0),
        )

        # node_order and node_order_pos
        h_node_order[m], h_node_order_pos[m] = _build_node_order(tree)

        # subtree stats
        dp = _depth_p_from_tree(tree)
        h_dsum[m], h_lcnt[m] = _build_subtree_stats(tree, dp)

        # leaf_row_sum
        h_lrs[m] = _build_leaf_row_sum(h_parent[m], h_edge_len[m], n_leaves)

        # ref_cross_children from anchor (valid since all chains start from T_ref)
        h_rcc[m] = anchor.ref_cross.astype(np.float32)

        # A and B
        A_m, B_m = _compute_AB(h_parent[m], h_edge_len[m], d_ref_flat, n_leaves)
        h_A[m] = A_m
        h_B[m] = B_m

    # Per-chain RNG seeds via SeedSequence (D-A8)
    ss = np.random.SeedSequence(global_seed)
    seed_arr = ss.generate_state(M * 2, dtype=np.uint64)
    h_rng = seed_arr.reshape(M, 2)

    # Felsenstein state (optional — only if alignment and model provided)
    fels_kwargs: dict = dict(
        n_states=0, n_patterns=0,
        partials=None, P_mat=None, log_scale=None, log_L=None,
        scratch=None, scratch_log_scale=None, proposal_log_L=None,
        save_parent=None, save_lc=None, save_rc=None,
        save_edge_len=None, save_dsum=None, save_lrs=None,
        save_rcc=None, save_AB=None, save_P_mat_row=None,
    )

    if alignment is not None and model is not None:
        n_states = model.n_states
        n_patterns = int(alignment.patterns.shape[1])

        # Tip partials: map tree leaf names to alignment rows
        aln_row = {lbl: j for j, lbl in enumerate(alignment.index.labels)}
        if alignment.seq_type == "DNA":
            raw_tip = _tip_partials_dna(alignment.patterns)
        else:
            raw_tip = _tip_partials_aa(alignment.patterns)
        tip_partials = np.zeros((n_leaves, n_states, n_patterns), dtype=np.float32)
        for i in range(n_leaves):
            tip_partials[i] = raw_tip[aln_row[tree0.names[i]]]

        # P_mat and initial partials (same for all chains since they share topology)
        P_mat_0 = _build_P_mat_chain(h_edge_len[0], n_nodes, model)
        partials_0, log_scale_0, log_L_0 = _init_partials(
            tip_partials, P_mat_0, h_node_order[0],
            model.freqs, alignment.weights.astype(np.float64),
        )

        h_partials = np.tile(partials_0[np.newaxis], (M, 1, 1, 1))
        h_P_mat = np.tile(P_mat_0[np.newaxis], (M, 1, 1, 1))
        h_log_scale = np.tile(log_scale_0[np.newaxis], (M, 1))
        h_log_L = np.full(M, log_L_0, dtype=np.float64)
        # Proposal buffers (full Felsenstein written here on each step; committed on accept)
        h_scratch = np.zeros((M, n_nodes, n_states, n_patterns), dtype=np.float32)
        h_scratch_log_scale = np.zeros((M, n_patterns), dtype=np.float64)
        h_proposal_log_L = np.zeros(M, dtype=np.float64)
        # Rollback buffers (filled by thread 0 before each move)
        h_save_parent = np.empty((M, n_nodes), dtype=np.int32)
        h_save_lc = np.empty((M, n_nodes), dtype=np.int32)
        h_save_rc = np.empty((M, n_nodes), dtype=np.int32)
        h_save_edge_len = np.empty((M, n_nodes), dtype=np.float32)
        h_save_dsum = np.empty((M, n_nodes), dtype=np.float32)
        h_save_lrs = np.empty((M, n_leaves), dtype=np.float32)
        h_save_rcc = np.empty((M, n_nodes), dtype=np.float32)
        h_save_AB = np.zeros((M, 2), dtype=np.float64)
        h_save_P_mat_row = np.zeros((M, n_states, n_states), dtype=np.float32)

        fels_kwargs = dict(
            n_states=n_states,
            n_patterns=n_patterns,
            partials=cuda.to_device(h_partials),
            P_mat=cuda.to_device(h_P_mat),
            log_scale=cuda.to_device(h_log_scale),
            log_L=cuda.to_device(h_log_L),
            scratch=cuda.to_device(h_scratch),
            scratch_log_scale=cuda.to_device(h_scratch_log_scale),
            proposal_log_L=cuda.to_device(h_proposal_log_L),
            save_parent=cuda.to_device(h_save_parent),
            save_lc=cuda.to_device(h_save_lc),
            save_rc=cuda.to_device(h_save_rc),
            save_edge_len=cuda.to_device(h_save_edge_len),
            save_dsum=cuda.to_device(h_save_dsum),
            save_lrs=cuda.to_device(h_save_lrs),
            save_rcc=cuda.to_device(h_save_rcc),
            save_AB=cuda.to_device(h_save_AB),
            save_P_mat_row=cuda.to_device(h_save_P_mat_row),
        )

    return ChainTrees(
        M=M,
        n_nodes=n_nodes,
        n_leaves=n_leaves,
        n_internal=n_internal,
        n_pairs=n_pairs,
        C_ref=anchor.C_ref,
        parent=cuda.to_device(h_parent),
        left_child=cuda.to_device(h_lc),
        right_child=cuda.to_device(h_rc),
        edge_len=cuda.to_device(h_edge_len),
        node_order=cuda.to_device(h_node_order),
        node_order_pos=cuda.to_device(h_node_order_pos),
        subtree_depth_sum=cuda.to_device(h_dsum),
        subtree_leaf_cnt=cuda.to_device(h_lcnt),
        leaf_row_sum=cuda.to_device(h_lrs),
        ref_cross_children=cuda.to_device(h_rcc),
        A=cuda.to_device(h_A),
        B=cuda.to_device(h_B),
        rng_state=cuda.to_device(h_rng),
        **fels_kwargs,
    )


# ---------------------------------------------------------------------------
# RNG device functions (xorshift128+, Ref: D-A8)

@cuda.jit(device=True)
def _xorshift128plus(s0: numba.uint64, s1: numba.uint64):
    """One xorshift128+ step. Returns (result, new_s0, new_s1)."""
    x = s0
    y = s1
    s0 = y
    x ^= x << numba.uint64(23)
    x ^= x >> numba.uint64(17)
    x ^= y
    x ^= y >> numba.uint64(26)
    s1 = x
    return (s0 + s1), s0, s1


@cuda.jit(device=True)
def _uniform_float(s0: numba.uint64, s1: numba.uint64):
    """Draw float32 uniform in [0, 1). Returns (u, new_s0, new_s1)."""
    r, s0, s1 = _xorshift128plus(s0, s1)
    u = numba.float32(r >> numba.uint64(11)) * numba.float32(1.0 / 9007199254740992.0)
    return u, s0, s1


@cuda.jit(device=True)
def _normal_float(s0: numba.uint64, s1: numba.uint64):
    """Draw float32 Normal(0,1) via Box-Muller. Returns (z, new_s0, new_s1)."""
    u1, s0, s1 = _uniform_float(s0, s1)
    u2, s0, s1 = _uniform_float(s0, s1)
    # Guard against log(0)
    if u1 < numba.float32(1e-20):
        u1 = numba.float32(1e-20)
    r = math.sqrt(-2.0 * math.log(numba.float64(u1)))
    z = numba.float32(r) * numba.float32(math.cos(2.0 * math.pi * numba.float64(u2)))
    return z, s0, s1


# ---------------------------------------------------------------------------
# Topology helper device functions

@cuda.jit(device=True)
def _depth_of_node(
    m: numba.int32,
    node: numba.int32,
    parent,         # int32 (M, n_nodes)
    edge_len,       # float32 (M, n_nodes)
) -> numba.float64:
    """Cumulative branch length from root to node. Thread 0 only."""
    d = numba.float64(0.0)
    k = node
    while True:
        p = parent[m, k]
        if p == numba.int32(-1):
            break
        d += numba.float64(edge_len[m, k])
        k = p
    return d


@cuda.jit(device=True)
def _compute_cross_ref(
    m: numba.int32,
    node1: numba.int32,
    node2: numba.int32,
    stop1: numba.int32,   # ancestor of node1; stop walk at this node
    stop2: numba.int32,   # ancestor of node2; stop walk at this node
    parent,               # int32 (M, n_nodes)
    d_ref_flat,           # float32 (n_pairs,)
    n_leaves: numba.int32,
) -> numba.float64:
    """
    Sum d_ref(i, j) for all leaf pairs (i in subtree(node1), j in subtree(node2)).

    Uses cuda.local.array for membership testing (size _MAX_LEAVES = 512).
    Thread 0 only.
    """
    in1 = cuda.local.array(_MAX_LEAVES, numba.boolean)
    in2 = cuda.local.array(_MAX_LEAVES, numba.boolean)

    for i in range(n_leaves):
        k = i
        found = False
        while k != numba.int32(-1):
            if k == node1:
                found = True
                break
            if k == stop1:
                break
            k = parent[m, k]
        in1[i] = found

    for j in range(n_leaves):
        k = j
        found = False
        while k != numba.int32(-1):
            if k == node2:
                found = True
                break
            if k == stop2:
                break
            k = parent[m, k]
        in2[j] = found

    total = numba.float64(0.0)
    for i in range(n_leaves):
        if not in1[i]:
            continue
        for j in range(n_leaves):
            if not in2[j]:
                continue
            ii = numba.int32(i) if i < j else numba.int32(j)
            jj = numba.int32(j) if i < j else numba.int32(i)
            total += numba.float64(d_ref_flat[_pair_idx_d(ii, jj, n_leaves)])
    return total


# ---------------------------------------------------------------------------
# NNI device function

@cuda.jit(device=True)
def nni_device(
    m: numba.int32,
    u: numba.int32,         # chosen internal non-root node
    swap_left: numba.boolean,  # True → swap left child of u with sibling
    parent,                 # int32 (M, n_nodes)
    left_child,             # int32 (M, n_nodes)
    right_child,            # int32 (M, n_nodes)
    edge_len,               # float32 (M, n_nodes)
    node_order,             # int32 (M, n_internal, 3)
    node_order_pos,         # int32 (M, n_nodes)
    subtree_depth_sum,      # float32 (M, n_nodes)
    subtree_leaf_cnt,       # int32  (M, n_nodes)
    leaf_row_sum,           # float32 (M, n_leaves)
    ref_cross_children,     # float32 (M, n_nodes)
    A,                      # float64 (M,)
    B,                      # float64 (M,)
    d_ref_flat,             # float32 (n_pairs,)
    R_ref,                  # float32 (n_leaves,) — row sums of d_ref
    n_leaves: numba.int32,
) -> numba.float64:
    """
    Apply NNI to chain m. Thread 0 only. Returns log_hastings = 0.0.

    Swaps child A_node (left_child[u] if swap_left, else right_child[u])
    with sibling C_node (the other child of parent(u)).
    """
    p = parent[m, u]

    lc_u = left_child[m, u]
    rc_u = right_child[m, u]
    A_node = lc_u if swap_left else rc_u
    B_node = rc_u if swap_left else lc_u

    lc_p = left_child[m, p]
    C_node = right_child[m, p] if lc_p == u else lc_p

    A_cnt = numba.float64(subtree_leaf_cnt[m, A_node])
    B_cnt = numba.float64(subtree_leaf_cnt[m, B_node])
    C_cnt = numba.float64(subtree_leaf_cnt[m, C_node])
    A_dsum = numba.float64(subtree_depth_sum[m, A_node])
    B_dsum = numba.float64(subtree_depth_sum[m, B_node])
    C_dsum = numba.float64(subtree_depth_sum[m, C_node])
    e_u = numba.float64(edge_len[m, u])

    depth_u = _depth_of_node(m, u, parent, edge_len)
    depth_p = depth_u - e_u

    # Cross-distance sums (chain tree distances) for delta-A
    S_AB = B_cnt * A_dsum + A_cnt * B_dsum - numba.float64(2.0) * depth_u * A_cnt * B_cnt
    S_BC = C_cnt * B_dsum + B_cnt * C_dsum - numba.float64(2.0) * depth_p * B_cnt * C_cnt

    # Outside-subtree terms: A×O pairs decrease by e_u; C×O pairs increase by e_u.
    # These are zero when p is the root (O_cnt=0), but nonzero for deeper NNI nodes.
    # root = 2*n_leaves - 2 for a fully binary rooted tree.
    root = numba.int32(2 * n_leaves - 2)
    O_cnt = numba.float64(n_leaves) - numba.float64(subtree_leaf_cnt[m, p])
    O_dsum = (numba.float64(subtree_depth_sum[m, root])
              - A_dsum - B_dsum - C_dsum)
    # Z = Σ_{x∈O} depth(LCA(p,x)): walk up from p to root; at each step, the
    # leaves in the sibling subtree (not on the path to p) have LCA depth = parent depth.
    Z = numba.float64(0.0)
    anc = p
    anc_depth = depth_p
    while True:
        par_anc = parent[m, anc]
        if par_anc == numba.int32(-1):
            break
        if left_child[m, par_anc] == anc:
            sib = right_child[m, par_anc]
        else:
            sib = left_child[m, par_anc]
        par_depth = anc_depth - numba.float64(edge_len[m, anc])
        Z += numba.float64(subtree_leaf_cnt[m, sib]) * par_depth
        anc = par_anc
        anc_depth = par_depth

    S_CO_minus_S_AO = ((C_cnt - A_cnt) * O_dsum
                       + O_cnt * (C_dsum - A_dsum)
                       - numba.float64(2.0) * (C_cnt - A_cnt) * Z)
    delta_A = (numba.float64(2.0) * e_u * (S_AB - S_BC + S_CO_minus_S_AO)
               + e_u * e_u * (A_cnt * B_cnt + B_cnt * C_cnt
                              + (A_cnt + C_cnt) * O_cnt))

    # Cross-reference sums for delta-B (pre-topology; ref_cross_AB uses old subtree of u)
    ref_cross_AB = numba.float64(ref_cross_children[m, u])
    # ref_cross(B,C): compute from d_ref_flat; u is stop for B, p is stop for C
    ref_cross_BC = _compute_cross_ref(m, B_node, C_node, u, p, parent, d_ref_flat, n_leaves)

    # Apply topology change
    parent[m, A_node] = p
    parent[m, C_node] = u
    if left_child[m, p] == C_node:
        left_child[m, p] = A_node
    else:
        right_child[m, p] = A_node
    if swap_left:
        left_child[m, u] = C_node
    else:
        right_child[m, u] = C_node

    # Rebuild node_order by DFS post-order.  NNI can break the quarimo index
    # property when C_node is internal and was positioned after u in node_order
    # (its index < u's index), making the old "positions are stable" assumption
    # invalid.  Without a rebuild, dsum[root] ends up wrong, which corrupts
    # O_dsum and causes a large spurious term in delta_A even when O_cnt = 0.
    n_nodes_nni = numba.int32(2 * n_leaves - 1)
    _rebuild_node_order_dfs_device(
        m, left_child, right_child, node_order, node_order_pos,
        n_leaves, n_nodes_nni,
    )

    # Recompute subtree_depth_sum and subtree_leaf_cnt for all nodes from
    # scratch using the now-valid post-order.
    n_internal = n_leaves - numba.int32(1)
    for kk in range(n_leaves):
        d_kk = numba.float64(0.0)
        j = kk
        while j != numba.int32(-1):
            d_kk += numba.float64(edge_len[m, j])
            j = parent[m, j]
        subtree_depth_sum[m, kk] = numba.float32(d_kk)
        subtree_leaf_cnt[m, kk] = numba.int32(1)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_depth_sum[m, nd] = numba.float32(
            numba.float64(subtree_depth_sum[m, lc])
            + numba.float64(subtree_depth_sum[m, rc])
        )
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    # leaf_row_sum updates: A gains |B|*e_u, B gains (|A|-|C|)*e_u, C loses |B|*e_u.
    # Also track A/C leaf membership (for delta-B outside terms) and accumulate
    # ref_lrs_A = Σ_{a∈A} R_ref[a], ref_lrs_C = Σ_{c∈C} R_ref[c].
    in_a_arr = cuda.local.array(_MAX_LEAVES, numba.boolean)
    in_c_arr = cuda.local.array(_MAX_LEAVES, numba.boolean)
    ref_lrs_A = numba.float64(0.0)
    ref_lrs_C = numba.float64(0.0)

    delta_lrs_A = numba.float32(B_cnt * e_u)
    delta_lrs_B = numba.float32((A_cnt - C_cnt) * e_u)
    delta_lrs_C = numba.float32(-B_cnt * e_u)
    for i in range(n_leaves):
        # Determine subtree membership (walk to A_node, B_node, C_node, or p).
        # Membership detection works with either old or new topology because the
        # walk terminates at the subtree-root node before reaching its (changed) parent.
        k = i
        in_A = False
        in_B = False
        in_C = False
        while k != numba.int32(-1):
            if k == A_node:
                in_A = True
                break
            if k == B_node:
                in_B = True
                break
            if k == C_node:
                in_C = True
                break
            if k == p:
                break
            k = parent[m, k]
        in_a_arr[i] = in_A
        in_c_arr[i] = in_C
        if in_A:
            leaf_row_sum[m, i] += delta_lrs_A
            ref_lrs_A += numba.float64(R_ref[i])
        elif in_B:
            leaf_row_sum[m, i] += delta_lrs_B
        elif in_C:
            leaf_row_sum[m, i] += delta_lrs_C
            ref_lrs_C += numba.float64(R_ref[i])

    # delta-B outside terms: A×O pairs decrease by e_u; C×O pairs increase by e_u.
    # ref_cross_CO - ref_cross_AO = (ref_lrs_C - ref_lrs_A)
    #                               - (ref_cross_BC - ref_cross_AB)
    #                               - 2*(S_CC_ref - S_AA_ref)
    # where S_AA_ref and S_CC_ref are within-subtree reference pair sums.
    S_AA_ref = numba.float64(0.0)
    S_CC_ref = numba.float64(0.0)
    for i in range(n_leaves):
        for j in range(i + 1, n_leaves):
            if in_a_arr[i] and in_a_arr[j]:
                S_AA_ref += numba.float64(
                    d_ref_flat[_pair_idx_d(numba.int32(i), numba.int32(j), n_leaves)]
                )
            elif in_c_arr[i] and in_c_arr[j]:
                S_CC_ref += numba.float64(
                    d_ref_flat[_pair_idx_d(numba.int32(i), numba.int32(j), n_leaves)]
                )

    ref_cross_CO_minus_AO = ((ref_lrs_C - ref_lrs_A)
                              - (ref_cross_BC - ref_cross_AB)
                              - numba.float64(2.0) * (S_CC_ref - S_AA_ref))
    delta_B = e_u * (ref_cross_AB - ref_cross_BC + ref_cross_CO_minus_AO)

    # ref_cross_children updates
    ref_cross_children[m, u] = numba.float32(ref_cross_BC)
    # ref_cross_children[p] = ref_cross_old[p] + ref_cross_old[u] - ref_cross_new[u]
    ref_cross_children[m, p] = numba.float32(
        numba.float64(ref_cross_children[m, p]) + ref_cross_AB - ref_cross_BC
    )
    # Ancestors of p: unchanged (same leaf sets on each side)

    # Update A and B
    A[m] += delta_A
    B[m] += delta_B

    return numba.float64(0.0)


# ---------------------------------------------------------------------------
# Branch slide device function

@cuda.jit(device=True)
def branch_slide_device(
    m: numba.int32,
    k: numba.int32,         # leaf index (0..n_leaves-1)
    delta: numba.float32,   # Normal(0, sigma) draw
    parent,                 # int32 (M, n_nodes)
    edge_len,               # float32 (M, n_nodes)
    subtree_depth_sum,      # float32 (M, n_nodes)
    leaf_row_sum,           # float32 (M, n_leaves)
    R_ref,                  # float32 (n_leaves,)
    A,                      # float64 (M,)
    B,                      # float64 (M,)
    n_leaves: numba.int32,
) -> numba.float64:
    """
    Add delta to leaf k's edge length (reflect at 0). Thread 0 only.
    Returns log_hastings = 0.0 (symmetric proposal).
    """
    old_len = numba.float64(edge_len[m, k])
    new_len = old_len + numba.float64(delta)
    if new_len < numba.float64(0.0):
        new_len = -new_len  # reflect at zero
    delta_actual = numba.float32(new_len - old_len)
    edge_len[m, k] = numba.float32(new_len)

    # delta-A = 2*delta_actual*leaf_row_sum[k] + (n_leaves-1)*delta_actual^2
    lrs_k = numba.float64(leaf_row_sum[m, k])
    d_act64 = numba.float64(delta_actual)
    delta_A = (numba.float64(2.0) * d_act64 * lrs_k
               + numba.float64(n_leaves - 1) * d_act64 * d_act64)

    # delta-B = delta_actual * R_ref[k]
    delta_B = d_act64 * numba.float64(R_ref[k])

    # Update subtree_depth_sum along path from k to root
    j = k
    while j != numba.int32(-1):
        subtree_depth_sum[m, j] = numba.float32(
            numba.float64(subtree_depth_sum[m, j]) + d_act64
        )
        j = parent[m, j]

    # Update leaf_row_sum
    for i in range(n_leaves):
        if i == k:
            leaf_row_sum[m, i] += numba.float32(numba.float64(n_leaves - 1) * d_act64)
        else:
            leaf_row_sum[m, i] += delta_actual

    A[m] += delta_A
    B[m] += delta_B
    return numba.float64(0.0)


# ---------------------------------------------------------------------------
# Branch scale device function

@cuda.jit(device=True)
def branch_scale_device(
    m: numba.int32,
    c: numba.float64,       # scale factor = exp(U), U ~ Uniform(-w/2, w/2)
    log_hr: numba.float64,  # n_branches * U, computed by caller
    parent,                 # int32 (M, n_nodes)
    edge_len,               # float32 (M, n_nodes)
    subtree_depth_sum,      # float32 (M, n_nodes)
    leaf_row_sum,           # float32 (M, n_leaves)
    A,                      # float64 (M,)
    B,                      # float64 (M,)
    n_nodes: numba.int32,
    n_leaves: numba.int32,
) -> numba.float64:
    """
    Multiply all finite edge lengths by c. Thread 0 only.
    Returns log_hastings = log_hr (n_branches * U).
    """
    c32 = numba.float32(c)
    for k in range(n_nodes):
        el = edge_len[m, k]
        if el > numba.float32(0.0):  # all stored edge_lens are >= 0 (root stores 0)
            edge_len[m, k] = el * c32

    # subtree_depth_sum and leaf_row_sum scale by c
    for k in range(n_nodes):
        subtree_depth_sum[m, k] = numba.float32(
            numba.float64(subtree_depth_sum[m, k]) * c
        )
    for k in range(n_leaves):
        leaf_row_sum[m, k] = numba.float32(
            numba.float64(leaf_row_sum[m, k]) * c
        )

    # A scales by c^2, B scales by c
    A[m] = A[m] * c * c
    B[m] = B[m] * c
    return log_hr


# ---------------------------------------------------------------------------
# Patristic distance device function

@cuda.jit(device=True)
def _patristic_dist_d(
    m: numba.int32,
    i: numba.int32,
    j: numba.int32,
    parent,       # int32 (M, n_nodes)
    edge_len,     # float32 (M, n_nodes)
) -> numba.float64:
    """Patristic distance between nodes i and j via LCA walk. Thread 0 only."""
    di = numba.int32(0)
    k = numba.int32(i)
    while parent[m, k] != numba.int32(-1):
        di += numba.int32(1)
        k = parent[m, k]

    dj = numba.int32(0)
    k = numba.int32(j)
    while parent[m, k] != numba.int32(-1):
        dj += numba.int32(1)
        k = parent[m, k]

    a = numba.int32(i)
    b = numba.int32(j)
    da = di
    db = dj
    while da > db:
        a = parent[m, a]
        da -= numba.int32(1)
    while db > da:
        b = parent[m, b]
        db -= numba.int32(1)
    while a != b:
        a = parent[m, a]
        b = parent[m, b]
    lca = a

    dist = numba.float64(0.0)
    k = numba.int32(i)
    while k != lca:
        dist += numba.float64(edge_len[m, k])
        k = parent[m, k]
    k = numba.int32(j)
    while k != lca:
        dist += numba.float64(edge_len[m, k])
        k = parent[m, k]
    return dist


# ---------------------------------------------------------------------------
# DFS post-order node_order rebuild

# Worst-case DFS stack depth = 2 × tree_depth; upper-bounded by 2 × _MAX_LEAVES
# for caterpillar trees.
_SPR_STACK: int = 2 * _MAX_LEAVES


@cuda.jit(device=True)
def _rebuild_node_order_dfs_device(
    m: numba.int32,
    left_child,      # int32 (M, n_nodes)
    right_child,     # int32 (M, n_nodes)
    node_order,      # int32 (M, n_internal, 3)
    node_order_pos,  # int32 (M, n_nodes)
    n_leaves: numba.int32,
    n_nodes: numba.int32,
) -> None:
    """
    Rebuild node_order and node_order_pos for chain m by iterative DFS post-order.
    Thread 0 only. Required after an accepted SPR because SPR breaks the quarimo
    index property (parent_index > child_index) by repurposing prune_par's slot.
    """
    nd_stack = cuda.local.array(_SPR_STACK, numba.int32)
    ph_stack = cuda.local.array(_SPR_STACK, numba.int32)

    root = numba.int32(n_nodes - 1)
    nd_stack[0] = root
    ph_stack[0] = numba.int32(0)
    sp = numba.int32(1)
    row = numba.int32(0)

    while sp > numba.int32(0):
        sp -= numba.int32(1)
        nd = nd_stack[sp]
        ph = ph_stack[sp]
        if ph == numba.int32(1):
            node_order[m, row, 0] = nd
            node_order[m, row, 1] = left_child[m, nd]
            node_order[m, row, 2] = right_child[m, nd]
            node_order_pos[m, nd] = row
            row += numba.int32(1)
        else:
            # Push self back as ready-to-emit, then children (right before left
            # so that left is popped first, giving left-first post-order).
            nd_stack[sp] = nd
            ph_stack[sp] = numba.int32(1)
            sp += numba.int32(1)
            rc_nd = right_child[m, nd]
            lc_nd = left_child[m, nd]
            if rc_nd >= n_leaves:
                nd_stack[sp] = rc_nd
                ph_stack[sp] = numba.int32(0)
                sp += numba.int32(1)
            if lc_nd >= n_leaves:
                nd_stack[sp] = lc_nd
                ph_stack[sp] = numba.int32(0)
                sp += numba.int32(1)


# ---------------------------------------------------------------------------
# SPR device function

@cuda.jit(device=True)
def spr_device(
    m: numba.int32,
    prune_node: numba.int32,   # node whose subtree is detached
    graft_child: numba.int32,  # child end of the graft edge to split
    parent,                    # int32 (M, n_nodes)
    left_child,                # int32 (M, n_nodes)
    right_child,               # int32 (M, n_nodes)
    edge_len,                  # float32 (M, n_nodes)
    node_order,                # int32 (M, n_internal, 3)
    node_order_pos,            # int32 (M, n_nodes)
    subtree_depth_sum,         # float32 (M, n_nodes)
    subtree_leaf_cnt,          # int32  (M, n_nodes)
    leaf_row_sum,              # float32 (M, n_leaves)
    ref_cross_children,        # float32 (M, n_nodes)
    A,                         # float64 (M,)
    B,                         # float64 (M,)
    d_ref_flat,                # float32 (n_pairs,)
    n_leaves: numba.int32,
    n_nodes: numba.int32,
) -> numba.float64:
    """
    Apply SPR to chain m. Thread 0 only. Returns log_hastings = 0.0.

    Detaches the subtree rooted at prune_node from prune_par, collapses
    prune_par by merging prune_sib's edge, then regrafts by splitting the
    edge (parent[graft_child] → graft_child), reusing prune_par's slot as
    the new internal node. A, B, subtree stats, leaf_row_sum, and
    ref_cross_children are recomputed from scratch (O(n^2) for n ≈ 20).
    P_mat recomputation is the caller's responsibility (all n_nodes-1 edges).

    Ref: SCALEABLE_SPEC.md D-A7.
    """
    prune_par = parent[m, prune_node]

    # prune_node is root
    if prune_par == numba.int32(-1):
        return numba.float64(-math.inf)

    # prune_par is root — collapsing root is illegal (root index is fixed)
    prune_gpar = parent[m, prune_par]
    if prune_gpar == numba.int32(-1):
        return numba.float64(-math.inf)

    # graft_child is root (no edge above it to split)
    if parent[m, graft_child] == numba.int32(-1):
        return numba.float64(-math.inf)

    # trivial or degenerate graft targets
    if graft_child == prune_node:
        return numba.float64(-math.inf)
    if graft_child == prune_par:
        return numba.float64(-math.inf)

    # graft_child must not be in prune_node's subtree (would graft into detached part)
    k = parent[m, graft_child]
    while k != numba.int32(-1):
        if k == prune_node:
            return numba.float64(-math.inf)
        k = parent[m, k]

    # Identify prune_sib
    if left_child[m, prune_par] == prune_node:
        prune_sib = right_child[m, prune_par]
    else:
        prune_sib = left_child[m, prune_par]

    e_pp = numba.float64(edge_len[m, prune_par])
    e_ps = numba.float64(edge_len[m, prune_sib])
    graft_par = parent[m, graft_child]
    e_gc = numba.float64(edge_len[m, graft_child])

    # Step 1 — collapse prune_par: connect prune_sib directly to prune_gpar
    if left_child[m, prune_gpar] == prune_par:
        left_child[m, prune_gpar] = prune_sib
    else:
        right_child[m, prune_gpar] = prune_sib
    parent[m, prune_sib] = prune_gpar
    edge_len[m, prune_sib] = numba.float32(e_pp + e_ps)

    # Step 2 — determine actual graft parent after collapse
    # If graft_par was prune_par (now removed), its role falls to prune_gpar.
    if graft_par == prune_par:
        actual_graft_par = prune_gpar
    else:
        actual_graft_par = graft_par

    # Step 3 — regraft: split graft_child's edge using prune_par's slot.
    # When graft_child == prune_sib (i.e. graft_par == prune_par), Step 1 merged
    # prune_par's edge into prune_sib's edge, making the effective edge e_pp+e_ps.
    # Split that merged edge, not the original e_gc (= e_ps only).
    if graft_child == prune_sib:
        e_gc_split = e_pp + e_ps
    else:
        e_gc_split = e_gc
    half = e_gc_split * numba.float64(0.5)
    if half < numba.float64(1e-6):
        half = numba.float64(1e-6)
    edge_len[m, graft_child] = numba.float32(half)
    edge_len[m, prune_par] = numba.float32(half)
    left_child[m, prune_par] = graft_child
    right_child[m, prune_par] = prune_node
    parent[m, prune_par] = actual_graft_par
    parent[m, graft_child] = prune_par
    # parent[m, prune_node] is already prune_par — no change needed
    if left_child[m, actual_graft_par] == graft_child:
        left_child[m, actual_graft_par] = prune_par
    else:
        right_child[m, actual_graft_par] = prune_par

    # Rebuild node_order (quarimo property is broken by the index reuse above)
    _rebuild_node_order_dfs_device(
        m, left_child, right_child, node_order, node_order_pos, n_leaves, n_nodes,
    )

    # Recompute leaf depths; internal stats propagated bottom-up via new order
    for kk in range(n_leaves):
        depth_kk = numba.float64(0.0)
        j = numba.int32(kk)
        while j != numba.int32(-1):
            depth_kk += numba.float64(edge_len[m, j])
            j = parent[m, j]
        subtree_depth_sum[m, kk] = numba.float32(depth_kk)
        subtree_leaf_cnt[m, kk] = numba.int32(1)

    n_internal = numba.int32(n_nodes - n_leaves)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_depth_sum[m, nd] = numba.float32(
            numba.float64(subtree_depth_sum[m, lc])
            + numba.float64(subtree_depth_sum[m, rc])
        )
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    # Recompute leaf_row_sum, A, B in one O(n^2) pass over leaf pairs
    for kk in range(n_leaves):
        leaf_row_sum[m, kk] = numba.float32(0.0)
    A_new = numba.float64(0.0)
    B_new = numba.float64(0.0)
    for ii in range(n_leaves):
        for jj in range(ii + 1, n_leaves):
            d = _patristic_dist_d(
                m, numba.int32(ii), numba.int32(jj), parent, edge_len
            )
            leaf_row_sum[m, ii] += numba.float32(d)
            leaf_row_sum[m, jj] += numba.float32(d)
            A_new += d * d
            B_new += d * numba.float64(
                d_ref_flat[_pair_idx_d(numba.int32(ii), numba.int32(jj), n_leaves)]
            )
    A[m] = A_new
    B[m] = B_new

    # Recompute ref_cross_children for all internal nodes
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        ref_cross_children[m, nd] = numba.float32(
            _compute_cross_ref(m, lc, rc, nd, nd, parent, d_ref_flat, n_leaves)
        )

    return numba.float64(0.0)
