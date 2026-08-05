"""
Mutable flat-packed chain trees for GPU-resident metadynamics sampling.

Each of M chains holds its own tree topology and CBS embedding scalars as
parallel arrays indexed [chain, node]. Device functions (NNI, branch_slide,
branch_scale, SPR) mutate these arrays in-place from thread 0 of the kstep_kernel.

Design notes
------------
- Collective variable: CBS (clade branch score), s = sqrt(A - 2B + C_ref).
  A = sum(l_v^2), B = sum(l_v * r_v) where r_v = reference branch length for
  clade at v (looked up from d_ref_hashes/d_ref_lengths at init; updated on
  topology changes).  Ref: hifuku.metric, kuhner1994branch.
- Incremental updates: branch_slide O(1), branch_scale O(1), NNI O(n) DFS,
  SPR O(n^2) full recompute.
- node_order[m, i, :] = [node, lc, rc] in post-order.  Rebuilt by DFS after
  NNI (to handle the case where C_node is internal) and SPR.
- node_order_pos[m, v] = i such that node_order[m, i, 0] == v; O(1) lookup.
- _MAX_LEAVES = 512 compile-time constant for cuda.local.array buffers.

Stage 2 adds: partials, P_mat, log_scale, log_L, scratch (full n_nodes depth),
scratch_log_scale, proposal_log_L, and rollback-save arrays. The kstep_kernel
runs a full Felsenstein into scratch each step and commits on accept.

Ref: SCALEABLE_SPEC.md D-A2, D-A7, D-A11.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numba
import numpy as np
from numba import cuda

from hifuku.alignment import Alignment
from hifuku.anchor_tree import AnchorTree
from hifuku.pruning import _tip_partials_dna, _tip_partials_aa
from hifuku.constants import _MAX_LEAVES, _SPR_STACK
from hifuku.metric import (
    build_split_ref, init_ref_len_by_node, compute_A, compute_B,
    update_A_branch_device, update_B_branch_device, update_scale_device,
    update_nni_b_device, update_nni_b3_device,
    split_key_device, lookup_ref_len_device,
)
from hifuku.substitution import EigenDecomp
from hifuku.tree_io import HifukuTree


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

    node_order[i] = [node, lc, rc] in post-order (non-root internals first,
    root last).
    """
    n = tree.n_nodes
    n_internal = n - tree.n_leaves
    order = np.empty((n_internal, 3), dtype=np.int32)
    pos = np.full(n, -1, dtype=np.int32)

    for idx, k in enumerate(tree.node_order):
        order[idx, 0] = k
        order[idx, 1] = int(tree.left_child[k])
        order[idx, 2] = int(tree.right_child[k])
        pos[k] = idx
    # Root
    r = tree.root
    idx = len(tree.node_order)
    order[idx, 0] = r
    order[idx, 1] = int(tree.left_child[r])
    order[idx, 2] = int(tree.right_child[r])
    pos[r] = idx
    return order, pos


def _build_subtree_leaf_cnt(tree: HifukuTree) -> np.ndarray:
    """subtree_leaf_cnt[v] = number of leaves in subtree(v), int32 (n_nodes,)."""
    n = tree.n_nodes
    lcnt = np.zeros(n, dtype=np.int32)
    for k in range(tree.n_leaves):
        lcnt[k] = 1
    for k in range(n - 2, tree.n_leaves - 1, -1):
        lc = int(tree.left_child[k])
        rc = int(tree.right_child[k])
        lcnt[k] = lcnt[lc] + lcnt[rc]
    r = tree.root
    lc = int(tree.left_child[r])
    rc = int(tree.right_child[r])
    lcnt[r] = lcnt[lc] + lcnt[rc]
    return lcnt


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
    C_ref        : float — sum(ref_lengths^2), constant CBS term
    n_ref        : int — n_nodes - 1, number of clade reference entries
    n_states     : int — 0 if Felsenstein state not initialized
    n_patterns   : int — 0 if Felsenstein state not initialized

    Device arrays (topology / metadynamics)
    ----------------------------------------
    parent           : int32  (M, n_nodes)
    left_child       : int32  (M, n_nodes)
    right_child      : int32  (M, n_nodes)
    edge_len         : float32 (M, n_nodes)
    node_order       : int32  (M, n_internal, 3)
    node_order_pos   : int32  (M, n_nodes)
    subtree_leaf_cnt : int32  (M, n_nodes)
    A                : float64 (M,)
    B                : float64 (M,)
    rng_state        : uint64  (M, 2)

    Device arrays (CBS embedding)
    ------------------------------
    ref_len_by_node : float32 (M, n_nodes) — per-chain ref branch length for clade at v
    d_ref_hashes    : uint64  (n_ref,)     — sorted clade hashes from reference tree
    d_ref_lengths   : float32 (n_ref,)     — ref branch lengths in hash order
    leaf_global_idx : int32   (n_leaves,)  — global TaxonTable index per leaf

    Device arrays (Felsenstein — None if not initialized)
    -------------------------------------------------------
    partials    : float32 (M, n_nodes, n_states, n_patterns)
    P_mat       : float32 (M, n_nodes, n_states, n_states)
    log_scale   : float64 (M, n_patterns)
    log_L       : float64 (M,)
    scratch     : float32 (M, n_nodes, n_states, n_patterns)
    scratch_log_scale : float64 (M, n_patterns)
    proposal_log_L    : float64 (M,)
    """
    M: int
    n_nodes: int
    n_leaves: int
    n_internal: int
    n_pairs: int
    C_ref: float
    n_ref: int

    parent: object
    left_child: object
    right_child: object
    edge_len: object
    node_order: object
    node_order_pos: object
    subtree_leaf_cnt: object
    A: object
    B: object
    rng_state: object

    # CBS embedding arrays
    ref_len_by_node: object   # float32 (M, n_nodes)
    d_ref_hashes: object      # uint64  (n_ref,)
    d_ref_lengths: object     # float32 (n_ref,)
    leaf_global_idx: object   # int32   (n_leaves,) — global TaxonTable index per leaf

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
    save_parent: object = None     # int32  (M, n_nodes)
    save_lc: object = None         # int32  (M, n_nodes)
    save_rc: object = None         # int32  (M, n_nodes)
    save_edge_len: object = None   # float32 (M, n_nodes)
    save_rln: object = None        # float32 (M, n_nodes) — rollback for ref_len_by_node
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

    # Build CBS reference table from tree0 (shared across all chains)
    split_ref = build_split_ref(tree0)
    n_ref = len(split_ref.ref_hashes)  # merged: one per unrooted split

    # Per-chain topology arrays (float32 edge_len as required by spec)
    h_parent = np.empty((M, n_nodes), dtype=np.int32)
    h_lc = np.empty((M, n_nodes), dtype=np.int32)
    h_rc = np.empty((M, n_nodes), dtype=np.int32)
    h_edge_len = np.empty((M, n_nodes), dtype=np.float32)
    h_node_order = np.empty((M, n_internal, 3), dtype=np.int32)
    h_node_order_pos = np.empty((M, n_nodes), dtype=np.int32)
    h_lcnt = np.empty((M, n_nodes), dtype=np.int32)
    h_rln = np.empty((M, n_nodes), dtype=np.float32)
    h_A = np.empty(M, dtype=np.float64)
    h_B = np.empty(M, dtype=np.float64)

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

        # subtree_leaf_cnt
        h_lcnt[m] = _build_subtree_leaf_cnt(tree)

        # CBS ref_len_by_node, A, B
        h_rln[m] = init_ref_len_by_node(tree, split_ref)
        h_A[m] = compute_A(tree)
        h_B[m] = compute_B(tree, h_rln[m])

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
        save_edge_len=None, save_rln=None, save_AB=None, save_P_mat_row=None,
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

        # P_mat and initial partials: computed per-chain so each chain has
        # the correct logL for its starting topology and edge lengths.
        h_partials = np.empty((M, n_nodes, n_states, n_patterns), dtype=np.float32)
        h_P_mat = np.empty((M, n_nodes, n_states, n_states), dtype=np.float32)
        h_log_scale = np.empty((M, n_patterns), dtype=np.float64)
        h_log_L = np.empty(M, dtype=np.float64)
        for m in range(M):
            P_mat_m = _build_P_mat_chain(h_edge_len[m], n_nodes, model)
            partials_m, log_scale_m, log_L_m = _init_partials(
                tip_partials, P_mat_m, h_node_order[m],
                model.freqs, alignment.weights.astype(np.float64),
            )
            h_partials[m] = partials_m
            h_P_mat[m] = P_mat_m
            h_log_scale[m] = log_scale_m
            h_log_L[m] = log_L_m
        # Proposal buffers (full Felsenstein written here on each step; committed on accept)
        h_scratch = np.zeros((M, n_nodes, n_states, n_patterns), dtype=np.float32)
        h_scratch_log_scale = np.zeros((M, n_patterns), dtype=np.float64)
        h_proposal_log_L = np.zeros(M, dtype=np.float64)
        # Rollback buffers (filled by thread 0 before each move)
        h_save_parent = np.empty((M, n_nodes), dtype=np.int32)
        h_save_lc = np.empty((M, n_nodes), dtype=np.int32)
        h_save_rc = np.empty((M, n_nodes), dtype=np.int32)
        h_save_edge_len = np.empty((M, n_nodes), dtype=np.float32)
        h_save_rln = np.empty((M, n_nodes), dtype=np.float32)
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
            save_rln=cuda.to_device(h_save_rln),
            save_AB=cuda.to_device(h_save_AB),
            save_P_mat_row=cuda.to_device(h_save_P_mat_row),
        )

    glidx = tree0.global_leaf_indices[:n_leaves].astype(np.int32)

    return ChainTrees(
        M=M,
        n_nodes=n_nodes,
        n_leaves=n_leaves,
        n_internal=n_internal,
        n_pairs=n_pairs,
        C_ref=split_ref.C,
        n_ref=n_ref,
        parent=cuda.to_device(h_parent),
        left_child=cuda.to_device(h_lc),
        right_child=cuda.to_device(h_rc),
        edge_len=cuda.to_device(h_edge_len),
        node_order=cuda.to_device(h_node_order),
        node_order_pos=cuda.to_device(h_node_order_pos),
        subtree_leaf_cnt=cuda.to_device(h_lcnt),
        A=cuda.to_device(h_A),
        B=cuda.to_device(h_B),
        rng_state=cuda.to_device(h_rng),
        ref_len_by_node=cuda.to_device(h_rln),
        d_ref_hashes=cuda.to_device(split_ref.ref_hashes),
        d_ref_lengths=cuda.to_device(split_ref.ref_lengths),
        leaf_global_idx=cuda.to_device(glidx),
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
# NNI device function

@cuda.jit(device=True)
def nni_device(
    m: numba.int32,
    u: numba.int32,             # chosen internal non-root node
    swap_left: numba.boolean,   # True → swap left child of u with sibling
    parent,                     # int32  (M, n_nodes)
    left_child,                 # int32  (M, n_nodes)
    right_child,                # int32  (M, n_nodes)
    edge_len,                   # float32 (M, n_nodes)
    node_order,                 # int32  (M, n_internal, 3)
    node_order_pos,             # int32  (M, n_nodes)
    subtree_leaf_cnt,           # int32  (M, n_nodes)
    A,                          # float64 (M,)
    B,                          # float64 (M,)
    ref_len_by_node,            # float32 (M, n_nodes)
    d_ref_hashes,               # uint64  (n_ref,)
    d_ref_lengths,              # float32 (n_ref,)
    n_ref: numba.int32,
    n_leaves: numba.int32,
    leaf_global_idx,            # int32   (n_leaves,) — global TaxonTable index per leaf
) -> numba.float64:
    """
    Apply NNI to chain m. Thread 0 only. Returns log_hastings = 0.0.

    Swaps child A_node (left_child[u] if swap_left, else right_child[u])
    with sibling C_node (the other child of parent(u)).
    CBS update: only clade(u) changes; A is unchanged (no branch lengths move).
    """
    p = parent[m, u]

    lc_u = left_child[m, u]
    rc_u = right_child[m, u]
    A_node = lc_u if swap_left else rc_u
    B_node = rc_u if swap_left else lc_u  # noqa: F841 — kept for readability

    lc_p = left_child[m, p]
    C_node = right_child[m, p] if lc_p == u else lc_p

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

    # Rebuild node_order by DFS post-order (D-019: always needed after NNI when
    # C_node is internal, because the quarimo index property may be broken).
    n_nodes_nni = numba.int32(2 * n_leaves - 1)
    _rebuild_node_order_dfs_device(
        m, left_child, right_child, node_order, node_order_pos,
        n_leaves, n_nodes_nni,
    )

    # Rebuild subtree_leaf_cnt in new post-order
    n_internal = n_leaves - numba.int32(1)
    for kk in range(n_leaves):
        subtree_leaf_cnt[m, kk] = numba.int32(1)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    # CBS: only clade(u) changed; update B and ref_len_by_node[m, u]
    l_u = numba.float32(edge_len[m, u])
    update_nni_b_device(
        m, u, l_u, B, ref_len_by_node,
        left_child, right_child,
        d_ref_hashes, d_ref_lengths, n_ref, n_leaves, leaf_global_idx,
    )

    return numba.float64(0.0)


# ---------------------------------------------------------------------------
# Branch slide device function

@cuda.jit(device=True)
def branch_slide_device(
    m: numba.int32,
    k: numba.int32,          # leaf index (0..n_leaves-1)
    delta: numba.float32,    # Normal(0, sigma) draw
    edge_len,                # float32 (M, n_nodes)
    A,                       # float64 (M,)
    B,                       # float64 (M,)
    ref_len_by_node,         # float32 (M, n_nodes)
) -> numba.float64:
    """
    Add delta to leaf k's edge length (reflect at 0). Thread 0 only.
    Returns log_hastings = 0.0 (symmetric proposal).
    CBS: O(1) update using update_A_branch_device and update_B_branch_device.
    """
    old_len = numba.float64(edge_len[m, k])
    new_len = old_len + numba.float64(delta)
    if new_len < numba.float64(0.0):
        new_len = -new_len
    edge_len[m, k] = numba.float32(new_len)
    A[m] = update_A_branch_device(A[m], old_len, new_len)
    B[m] = update_B_branch_device(B[m], new_len - old_len, ref_len_by_node[m, k])
    return numba.float64(0.0)


# ---------------------------------------------------------------------------
# Branch scale device function

@cuda.jit(device=True)
def branch_scale_device(
    m: numba.int32,
    c: numba.float64,       # scale factor = exp(U), U ~ Uniform(-w/2, w/2)
    log_hr: numba.float64,  # n_branches * U, computed by caller
    edge_len,               # float32 (M, n_nodes)
    A,                      # float64 (M,)
    B,                      # float64 (M,)
    n_nodes: numba.int32,
) -> numba.float64:
    """
    Multiply all finite edge lengths by c. Thread 0 only.
    Returns log_hastings = log_hr (n_branches * U).
    CBS: A *= c^2, B *= c via update_scale_device.
    """
    c32 = numba.float32(c)
    for k in range(n_nodes):
        el = edge_len[m, k]
        if el > numba.float32(0.0):
            edge_len[m, k] = el * c32
    new_A, new_B = update_scale_device(A[m], B[m], c)
    A[m] = new_A
    B[m] = new_B
    return log_hr




# ---------------------------------------------------------------------------
# DFS post-order node_order rebuild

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
    parent,                    # int32  (M, n_nodes)
    left_child,                # int32  (M, n_nodes)
    right_child,               # int32  (M, n_nodes)
    edge_len,                  # float32 (M, n_nodes)
    node_order,                # int32  (M, n_internal, 3)
    node_order_pos,            # int32  (M, n_nodes)
    subtree_leaf_cnt,          # int32  (M, n_nodes)
    A,                         # float64 (M,)
    B,                         # float64 (M,)
    ref_len_by_node,           # float32 (M, n_nodes)
    d_ref_hashes,              # uint64  (n_ref,)
    d_ref_lengths,             # float32 (n_ref,)
    n_ref: numba.int32,
    n_leaves: numba.int32,
    n_nodes: numba.int32,
    leaf_global_idx,           # int32   (n_leaves,) — global TaxonTable index per leaf
) -> numba.float64:
    """
    Apply SPR to chain m. Thread 0 only. Returns log_hastings = 0.0.

    Detaches the subtree rooted at prune_node from prune_par, collapses
    prune_par by merging prune_sib's edge, then regrafts by splitting the
    edge (parent[graft_child] → graft_child), reusing prune_par's slot as
    the new internal node.
    CBS: A, B, and ref_len_by_node are recomputed from scratch in O(n^2).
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
    if graft_par == prune_par:
        actual_graft_par = prune_gpar
    else:
        actual_graft_par = graft_par

    # Step 3 — regraft: split graft_child's edge using prune_par's slot.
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
    if left_child[m, actual_graft_par] == graft_child:
        left_child[m, actual_graft_par] = prune_par
    else:
        right_child[m, actual_graft_par] = prune_par

    # Rebuild node_order (quarimo property is broken by the index reuse above)
    _rebuild_node_order_dfs_device(
        m, left_child, right_child, node_order, node_order_pos, n_leaves, n_nodes,
    )

    # Rebuild subtree_leaf_cnt
    n_internal = numba.int32(n_nodes - n_leaves)
    for kk in range(n_leaves):
        subtree_leaf_cnt[m, kk] = numba.int32(1)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    # CBS: recompute A, B, and ref_len_by_node from scratch (O(n^2) DFS per node)
    A_new = numba.float64(0.0)
    B_new = numba.float64(0.0)
    n_nm1 = numba.int32(n_nodes - numba.int32(1))
    for v in range(n_nm1):
        l_v = numba.float64(edge_len[m, v])
        A_new = A_new + l_v * l_v
        h_v = split_key_device(v, m, left_child, right_child, n_leaves, leaf_global_idx)
        r_v = lookup_ref_len_device(h_v, d_ref_hashes, d_ref_lengths, n_ref)
        ref_len_by_node[m, v] = r_v
        B_new = B_new + l_v * numba.float64(r_v)
    A[m] = A_new
    B[m] = B_new

    return numba.float64(0.0)


# ---------------------------------------------------------------------------
# 2D three-anchor device functions
#
# These parallel the 1D functions above but maintain B1, B2, B3 (float32,
# one per CBS anchor) instead of a single B (float64).  The fused traversal
# computes each node's clade hash once and looks it up in all three tables.
# See PLAN_2D_CV.md Section 4.7.

@cuda.jit(device=True)
def nni_device_2d(
    m: numba.int32,
    u: numba.int32,
    swap_left: numba.boolean,
    parent,                 # int32  (M, n_nodes)
    left_child,             # int32  (M, n_nodes)
    right_child,            # int32  (M, n_nodes)
    edge_len,               # float32 (M, n_nodes)
    node_order,             # int32  (M, n_internal, 3)
    node_order_pos,         # int32  (M, n_nodes)
    subtree_leaf_cnt,       # int32  (M, n_nodes)
    A,                      # float64 (M,)
    B1,                     # float32 (M,)
    B2,                     # float32 (M,)
    B3,                     # float32 (M,)
    ref_len_by_node_1,      # float32 (M, n_nodes)
    ref_len_by_node_2,      # float32 (M, n_nodes)
    ref_len_by_node_3,      # float32 (M, n_nodes)
    d_ref_hashes_1,         # uint64  (n_ref,)
    d_ref_lengths_1,        # float32 (n_ref,)
    d_ref_hashes_2,         # uint64  (n_ref,)
    d_ref_lengths_2,        # float32 (n_ref,)
    d_ref_hashes_3,         # uint64  (n_ref,)
    d_ref_lengths_3,        # float32 (n_ref,)
    n_ref: numba.int32,
    n_leaves: numba.int32,
    leaf_global_idx,        # int32   (n_leaves,)
) -> numba.float64:
    """
    Apply NNI to chain m with three-anchor CBS update.  Thread 0 only.
    Returns log_hastings = 0.0.

    Topology change is identical to nni_device.  B1, B2, B3 are updated in a
    single fused pass (one clade hash, three lookups) via update_nni_b3_device.
    A is unchanged by NNI (branch lengths at u do not move).
    """
    p = parent[m, u]
    lc_u = left_child[m, u]
    rc_u = right_child[m, u]
    A_node = lc_u if swap_left else rc_u

    lc_p = left_child[m, p]
    C_node = right_child[m, p] if lc_p == u else lc_p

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

    n_nodes_2d = numba.int32(2 * n_leaves - 1)
    _rebuild_node_order_dfs_device(
        m, left_child, right_child, node_order, node_order_pos,
        n_leaves, n_nodes_2d,
    )

    n_internal = n_leaves - numba.int32(1)
    for kk in range(n_leaves):
        subtree_leaf_cnt[m, kk] = numba.int32(1)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    l_u = numba.float32(edge_len[m, u])
    update_nni_b3_device(
        m, u, l_u,
        B1, B2, B3,
        ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
        left_child, right_child,
        d_ref_hashes_1, d_ref_lengths_1,
        d_ref_hashes_2, d_ref_lengths_2,
        d_ref_hashes_3, d_ref_lengths_3,
        n_ref, n_leaves, leaf_global_idx,
    )

    return numba.float64(0.0)


@cuda.jit(device=True)
def branch_slide_device_2d(
    m: numba.int32,
    k: numba.int32,
    delta: numba.float32,
    edge_len,               # float32 (M, n_nodes)
    A,                      # float64 (M,)
    B1,                     # float32 (M,)
    B2,                     # float32 (M,)
    B3,                     # float32 (M,)
    ref_len_by_node_1,      # float32 (M, n_nodes)
    ref_len_by_node_2,      # float32 (M, n_nodes)
    ref_len_by_node_3,      # float32 (M, n_nodes)
) -> numba.float64:
    """
    Add delta to leaf k edge length (reflect at 0).  Thread 0 only.
    Returns log_hastings = 0.0 (symmetric proposal).
    Updates A once and B1, B2, B3 independently via their per-node ref lengths.
    """
    old_len = numba.float64(edge_len[m, k])
    new_len = old_len + numba.float64(delta)
    if new_len < numba.float64(0.0):
        new_len = -new_len
    edge_len[m, k] = numba.float32(new_len)
    A[m] = update_A_branch_device(A[m], old_len, new_len)
    delta_l = new_len - old_len
    B1[m] = numba.float32(
        numba.float64(B1[m]) + delta_l * numba.float64(ref_len_by_node_1[m, k])
    )
    B2[m] = numba.float32(
        numba.float64(B2[m]) + delta_l * numba.float64(ref_len_by_node_2[m, k])
    )
    B3[m] = numba.float32(
        numba.float64(B3[m]) + delta_l * numba.float64(ref_len_by_node_3[m, k])
    )
    return numba.float64(0.0)


@cuda.jit(device=True)
def branch_scale_device_2d(
    m: numba.int32,
    c: numba.float64,
    log_hr: numba.float64,
    edge_len,               # float32 (M, n_nodes)
    A,                      # float64 (M,)
    B1,                     # float32 (M,)
    B2,                     # float32 (M,)
    B3,                     # float32 (M,)
    n_nodes: numba.int32,
) -> numba.float64:
    """
    Multiply all finite edge lengths by c.  Thread 0 only.
    Returns log_hastings = log_hr.
    A *= c^2; B1, B2, B3 each multiply by c.
    """
    c32 = numba.float32(c)
    for k in range(n_nodes):
        el = edge_len[m, k]
        if el > numba.float32(0.0):
            edge_len[m, k] = el * c32
    A[m] = A[m] * c * c
    B1[m] = numba.float32(numba.float64(B1[m]) * c)
    B2[m] = numba.float32(numba.float64(B2[m]) * c)
    B3[m] = numba.float32(numba.float64(B3[m]) * c)
    return log_hr


@cuda.jit(device=True)
def spr_device_2d(
    m: numba.int32,
    prune_node: numba.int32,
    graft_child: numba.int32,
    parent,                 # int32  (M, n_nodes)
    left_child,             # int32  (M, n_nodes)
    right_child,            # int32  (M, n_nodes)
    edge_len,               # float32 (M, n_nodes)
    node_order,             # int32  (M, n_internal, 3)
    node_order_pos,         # int32  (M, n_nodes)
    subtree_leaf_cnt,       # int32  (M, n_nodes)
    A,                      # float64 (M,)
    B1,                     # float32 (M,)
    B2,                     # float32 (M,)
    B3,                     # float32 (M,)
    ref_len_by_node_1,      # float32 (M, n_nodes)
    ref_len_by_node_2,      # float32 (M, n_nodes)
    ref_len_by_node_3,      # float32 (M, n_nodes)
    d_ref_hashes_1,         # uint64  (n_ref,)
    d_ref_lengths_1,        # float32 (n_ref,)
    d_ref_hashes_2,         # uint64  (n_ref,)
    d_ref_lengths_2,        # float32 (n_ref,)
    d_ref_hashes_3,         # uint64  (n_ref,)
    d_ref_lengths_3,        # float32 (n_ref,)
    n_ref: numba.int32,
    n_leaves: numba.int32,
    n_nodes: numba.int32,
    leaf_global_idx,        # int32   (n_leaves,)
) -> numba.float64:
    """
    Apply SPR to chain m with three-anchor CBS update.  Thread 0 only.
    Returns log_hastings = 0.0.

    Topology change and validity guards are identical to spr_device.  The CBS
    recompute iterates once over all non-root nodes, computing each node's
    clade hash once and looking it up in all three anchor tables (fused single
    pass).
    """
    prune_par = parent[m, prune_node]
    if prune_par == numba.int32(-1):
        return numba.float64(-math.inf)
    prune_gpar = parent[m, prune_par]
    if prune_gpar == numba.int32(-1):
        return numba.float64(-math.inf)
    if parent[m, graft_child] == numba.int32(-1):
        return numba.float64(-math.inf)
    if graft_child == prune_node:
        return numba.float64(-math.inf)
    if graft_child == prune_par:
        return numba.float64(-math.inf)
    k = parent[m, graft_child]
    while k != numba.int32(-1):
        if k == prune_node:
            return numba.float64(-math.inf)
        k = parent[m, k]

    if left_child[m, prune_par] == prune_node:
        prune_sib = right_child[m, prune_par]
    else:
        prune_sib = left_child[m, prune_par]

    e_pp = numba.float64(edge_len[m, prune_par])
    e_ps = numba.float64(edge_len[m, prune_sib])
    graft_par = parent[m, graft_child]
    e_gc = numba.float64(edge_len[m, graft_child])

    if left_child[m, prune_gpar] == prune_par:
        left_child[m, prune_gpar] = prune_sib
    else:
        right_child[m, prune_gpar] = prune_sib
    parent[m, prune_sib] = prune_gpar
    edge_len[m, prune_sib] = numba.float32(e_pp + e_ps)

    if graft_par == prune_par:
        actual_graft_par = prune_gpar
    else:
        actual_graft_par = graft_par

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
    if left_child[m, actual_graft_par] == graft_child:
        left_child[m, actual_graft_par] = prune_par
    else:
        right_child[m, actual_graft_par] = prune_par

    _rebuild_node_order_dfs_device(
        m, left_child, right_child, node_order, node_order_pos, n_leaves, n_nodes,
    )

    n_internal = numba.int32(n_nodes - n_leaves)
    for kk in range(n_leaves):
        subtree_leaf_cnt[m, kk] = numba.int32(1)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    # Fused full recompute: one clade hash per node, three anchor lookups.
    A_new = numba.float64(0.0)
    B1_new = numba.float64(0.0)
    B2_new = numba.float64(0.0)
    B3_new = numba.float64(0.0)
    n_nm1 = numba.int32(n_nodes - numba.int32(1))
    for v in range(n_nm1):
        l_v = numba.float64(edge_len[m, v])
        A_new = A_new + l_v * l_v
        h_v = split_key_device(v, m, left_child, right_child, n_leaves, leaf_global_idx)
        r1 = lookup_ref_len_device(h_v, d_ref_hashes_1, d_ref_lengths_1, n_ref)
        r2 = lookup_ref_len_device(h_v, d_ref_hashes_2, d_ref_lengths_2, n_ref)
        r3 = lookup_ref_len_device(h_v, d_ref_hashes_3, d_ref_lengths_3, n_ref)
        ref_len_by_node_1[m, v] = r1
        ref_len_by_node_2[m, v] = r2
        ref_len_by_node_3[m, v] = r3
        B1_new = B1_new + l_v * numba.float64(r1)
        B2_new = B2_new + l_v * numba.float64(r2)
        B3_new = B3_new + l_v * numba.float64(r3)
    A[m] = A_new
    B1[m] = numba.float32(B1_new)
    B2[m] = numba.float32(B2_new)
    B3[m] = numba.float32(B3_new)

    return numba.float64(0.0)


# ---------------------------------------------------------------------------
# ChainTrees2D dataclass

@dataclass
class ChainTrees2D:
    """
    GPU-resident state for M independent chain trees with three CBS anchors.

    Extends the single-anchor ChainTrees pattern to three anchor distances.
    B1, B2, B3 are stored as separate contiguous float32 arrays so that a
    round where all M chains update Bk is stride-1 coalesced (PLAN_2D_CV.md
    Section 4.7).  A remains float64 and is anchor-independent.

    Attributes
    ----------
    M            : int
    n_nodes      : int
    n_leaves     : int
    n_internal   : int
    n_pairs      : int — n_leaves*(n_leaves-1)//2
    C1, C2, C3  : float — sum(ref_lengths_k^2), constant CBS terms per anchor
    n_ref        : int — n_nodes - 1 (same for all anchors; same taxon set)

    Device arrays (topology)
    ------------------------
    parent, left_child, right_child : int32  (M, n_nodes)
    edge_len                        : float32 (M, n_nodes)
    node_order                      : int32  (M, n_internal, 3)
    node_order_pos                  : int32  (M, n_nodes)
    subtree_leaf_cnt                : int32  (M, n_nodes)

    Device arrays (CBS embedding)
    ------------------------------
    A                  : float64 (M,) — anchor-independent
    B1, B2, B3         : float32 (M,) — per-anchor
    ref_len_by_node_1,
    ref_len_by_node_2,
    ref_len_by_node_3  : float32 (M, n_nodes) — per-chain per-anchor ref lengths
    d_ref_hashes_k     : uint64  (n_ref,) — sorted split hashes for anchor k
    d_ref_lengths_k    : float32 (n_ref,) — ref branch lengths for anchor k
    leaf_global_idx    : int32   (n_leaves,)

    Device arrays (Felsenstein — None if not initialized)
    -------------------------------------------------------
    partials, P_mat, log_scale, log_L, scratch, scratch_log_scale,
    proposal_log_L, save_parent, save_lc, save_rc, save_edge_len,
    save_rln_1, save_rln_2, save_rln_3, save_A, save_B1, save_B2,
    save_B3, save_P_mat_row
    """
    M: int
    n_nodes: int
    n_leaves: int
    n_internal: int
    n_pairs: int
    C1: float
    C2: float
    C3: float
    n_ref: int

    parent: object
    left_child: object
    right_child: object
    edge_len: object
    node_order: object
    node_order_pos: object
    subtree_leaf_cnt: object

    A: object    # float64 (M,)
    B1: object   # float32 (M,)
    B2: object   # float32 (M,)
    B3: object   # float32 (M,)

    ref_len_by_node_1: object   # float32 (M, n_nodes)
    ref_len_by_node_2: object   # float32 (M, n_nodes)
    ref_len_by_node_3: object   # float32 (M, n_nodes)

    d_ref_hashes_1: object      # uint64  (n_ref,)
    d_ref_lengths_1: object     # float32 (n_ref,)
    d_ref_hashes_2: object
    d_ref_lengths_2: object
    d_ref_hashes_3: object
    d_ref_lengths_3: object

    rng_state: object           # uint64  (M, 2)
    leaf_global_idx: object     # int32   (n_leaves,)

    n_states: int = 0
    n_patterns: int = 0
    partials: object = None
    P_mat: object = None
    log_scale: object = None
    log_L: object = None
    scratch: object = None
    scratch_log_scale: object = None
    proposal_log_L: object = None
    save_parent: object = None
    save_lc: object = None
    save_rc: object = None
    save_edge_len: object = None
    save_rln_1: object = None
    save_rln_2: object = None
    save_rln_3: object = None
    save_A: object = None
    save_B1: object = None
    save_B2: object = None
    save_B3: object = None
    save_P_mat_row: object = None


def init_chain_trees_2d(
    trees: list[HifukuTree],
    anchor_ref1: HifukuTree,
    anchor_ref2: HifukuTree,
    anchor_ref3: HifukuTree,
    global_seed: int = 0,
    alignment: Alignment | None = None,
    model: EigenDecomp | None = None,
) -> ChainTrees2D:
    """
    Initialize M chain trees against three CBS anchor trees.

    All trees (chains and anchors) must share the same global taxon namespace
    (identical leaf labels and global_leaf_indices).  The chain starting trees
    need not share a topology with any anchor.

    Parameters
    ----------
    trees       : M HifukuTree objects (chain starting states; same leaf set)
    anchor_ref1,
    anchor_ref2,
    anchor_ref3 : Three HifukuTree reference (anchor) trees.
    global_seed : reproducible RNG seed (per D-A8).
    alignment   : optional Alignment for Felsenstein initialization.
    model       : optional EigenDecomp for Felsenstein initialization.
    """
    M = len(trees)
    tree0 = trees[0]
    n_nodes = tree0.n_nodes
    n_leaves = tree0.n_leaves
    n_internal = n_nodes - n_leaves
    n_pairs = n_leaves * (n_leaves - 1) // 2

    if n_leaves != anchor_ref1.n_leaves:
        raise ValueError(
            f"chain trees have {n_leaves} leaves but anchor 1 has {anchor_ref1.n_leaves}"
        )
    if n_leaves != anchor_ref2.n_leaves:
        raise ValueError(
            f"chain trees have {n_leaves} leaves but anchor 2 has {anchor_ref2.n_leaves}"
        )
    if n_leaves != anchor_ref3.n_leaves:
        raise ValueError(
            f"chain trees have {n_leaves} leaves but anchor 3 has {anchor_ref3.n_leaves}"
        )

    split_ref1 = build_split_ref(anchor_ref1)
    split_ref2 = build_split_ref(anchor_ref2)
    split_ref3 = build_split_ref(anchor_ref3)
    n_ref = len(split_ref1.ref_hashes)  # merged: one per unrooted split

    h_parent = np.empty((M, n_nodes), dtype=np.int32)
    h_lc = np.empty((M, n_nodes), dtype=np.int32)
    h_rc = np.empty((M, n_nodes), dtype=np.int32)
    h_edge_len = np.empty((M, n_nodes), dtype=np.float32)
    h_node_order = np.empty((M, n_internal, 3), dtype=np.int32)
    h_node_order_pos = np.empty((M, n_nodes), dtype=np.int32)
    h_lcnt = np.empty((M, n_nodes), dtype=np.int32)
    h_rln1 = np.empty((M, n_nodes), dtype=np.float32)
    h_rln2 = np.empty((M, n_nodes), dtype=np.float32)
    h_rln3 = np.empty((M, n_nodes), dtype=np.float32)
    h_A = np.empty(M, dtype=np.float64)
    h_B1 = np.empty(M, dtype=np.float32)
    h_B2 = np.empty(M, dtype=np.float32)
    h_B3 = np.empty(M, dtype=np.float32)

    for m, tree in enumerate(trees):
        h_parent[m] = tree.parent.astype(np.int32)
        h_lc[m] = tree.left_child.astype(np.int32)
        h_rc[m] = tree.right_child.astype(np.int32)
        h_edge_len[m] = np.where(
            np.isfinite(tree.edge_len),
            tree.edge_len.astype(np.float32),
            np.float32(0.0),
        )
        h_node_order[m], h_node_order_pos[m] = _build_node_order(tree)
        h_lcnt[m] = _build_subtree_leaf_cnt(tree)
        h_rln1[m] = init_ref_len_by_node(tree, split_ref1)
        h_rln2[m] = init_ref_len_by_node(tree, split_ref2)
        h_rln3[m] = init_ref_len_by_node(tree, split_ref3)
        h_A[m] = compute_A(tree)
        h_B1[m] = np.float32(compute_B(tree, h_rln1[m]))
        h_B2[m] = np.float32(compute_B(tree, h_rln2[m]))
        h_B3[m] = np.float32(compute_B(tree, h_rln3[m]))

    ss = np.random.SeedSequence(global_seed)
    seed_arr = ss.generate_state(M * 2, dtype=np.uint64)
    h_rng = seed_arr.reshape(M, 2)

    fels_kwargs: dict = dict(
        n_states=0, n_patterns=0,
        partials=None, P_mat=None, log_scale=None, log_L=None,
        scratch=None, scratch_log_scale=None, proposal_log_L=None,
        save_parent=None, save_lc=None, save_rc=None,
        save_edge_len=None, save_rln_1=None, save_rln_2=None, save_rln_3=None,
        save_A=None, save_B1=None, save_B2=None, save_B3=None,
        save_P_mat_row=None,
    )

    if alignment is not None and model is not None:
        n_states = model.n_states
        n_patterns = int(alignment.patterns.shape[1])

        aln_row = {lbl: j for j, lbl in enumerate(alignment.index.labels)}
        if alignment.seq_type == "DNA":
            raw_tip = _tip_partials_dna(alignment.patterns)
        else:
            raw_tip = _tip_partials_aa(alignment.patterns)
        tip_partials = np.zeros((n_leaves, n_states, n_patterns), dtype=np.float32)
        for i in range(n_leaves):
            tip_partials[i] = raw_tip[aln_row[tree0.names[i]]]

        # P_mat and initial partials: computed per-chain so each chain has
        # the correct logL for its starting topology and edge lengths.
        h_partials = np.empty((M, n_nodes, n_states, n_patterns), dtype=np.float32)
        h_P_mat = np.empty((M, n_nodes, n_states, n_states), dtype=np.float32)
        h_log_scale = np.empty((M, n_patterns), dtype=np.float64)
        h_log_L = np.empty(M, dtype=np.float64)
        for m in range(M):
            P_mat_m = _build_P_mat_chain(h_edge_len[m], n_nodes, model)
            partials_m, log_scale_m, log_L_m = _init_partials(
                tip_partials, P_mat_m, h_node_order[m],
                model.freqs, alignment.weights.astype(np.float64),
            )
            h_partials[m] = partials_m
            h_P_mat[m] = P_mat_m
            h_log_scale[m] = log_scale_m
            h_log_L[m] = log_L_m
        h_scratch = np.zeros((M, n_nodes, n_states, n_patterns), dtype=np.float32)
        h_scratch_log_scale = np.zeros((M, n_patterns), dtype=np.float64)
        h_proposal_log_L = np.zeros(M, dtype=np.float64)
        h_save_parent = np.empty((M, n_nodes), dtype=np.int32)
        h_save_lc = np.empty((M, n_nodes), dtype=np.int32)
        h_save_rc = np.empty((M, n_nodes), dtype=np.int32)
        h_save_edge_len = np.empty((M, n_nodes), dtype=np.float32)
        h_save_rln1 = np.empty((M, n_nodes), dtype=np.float32)
        h_save_rln2 = np.empty((M, n_nodes), dtype=np.float32)
        h_save_rln3 = np.empty((M, n_nodes), dtype=np.float32)
        h_save_A = np.zeros(M, dtype=np.float64)
        h_save_B1 = np.zeros(M, dtype=np.float32)
        h_save_B2 = np.zeros(M, dtype=np.float32)
        h_save_B3 = np.zeros(M, dtype=np.float32)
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
            save_rln_1=cuda.to_device(h_save_rln1),
            save_rln_2=cuda.to_device(h_save_rln2),
            save_rln_3=cuda.to_device(h_save_rln3),
            save_A=cuda.to_device(h_save_A),
            save_B1=cuda.to_device(h_save_B1),
            save_B2=cuda.to_device(h_save_B2),
            save_B3=cuda.to_device(h_save_B3),
            save_P_mat_row=cuda.to_device(h_save_P_mat_row),
        )

    glidx = tree0.global_leaf_indices[:n_leaves].astype(np.int32)

    return ChainTrees2D(
        M=M,
        n_nodes=n_nodes,
        n_leaves=n_leaves,
        n_internal=n_internal,
        n_pairs=n_pairs,
        C1=split_ref1.C,
        C2=split_ref2.C,
        C3=split_ref3.C,
        n_ref=n_ref,
        parent=cuda.to_device(h_parent),
        left_child=cuda.to_device(h_lc),
        right_child=cuda.to_device(h_rc),
        edge_len=cuda.to_device(h_edge_len),
        node_order=cuda.to_device(h_node_order),
        node_order_pos=cuda.to_device(h_node_order_pos),
        subtree_leaf_cnt=cuda.to_device(h_lcnt),
        A=cuda.to_device(h_A),
        B1=cuda.to_device(h_B1),
        B2=cuda.to_device(h_B2),
        B3=cuda.to_device(h_B3),
        ref_len_by_node_1=cuda.to_device(h_rln1),
        ref_len_by_node_2=cuda.to_device(h_rln2),
        ref_len_by_node_3=cuda.to_device(h_rln3),
        d_ref_hashes_1=cuda.to_device(split_ref1.ref_hashes),
        d_ref_lengths_1=cuda.to_device(split_ref1.ref_lengths),
        d_ref_hashes_2=cuda.to_device(split_ref2.ref_hashes),
        d_ref_lengths_2=cuda.to_device(split_ref2.ref_lengths),
        d_ref_hashes_3=cuda.to_device(split_ref3.ref_hashes),
        d_ref_lengths_3=cuda.to_device(split_ref3.ref_lengths),
        rng_state=cuda.to_device(h_rng),
        leaf_global_idx=cuda.to_device(glidx),
        **fels_kwargs,
    )
