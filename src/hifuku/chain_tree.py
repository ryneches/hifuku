"""
Mutable flat-packed chain trees for the GPU-resident tree-space survey.

Each of M chains holds its own tree topology and branch-score scalars as parallel
arrays indexed [chain, node]. Device functions (NNI, branch_slide, branch_scale,
SPR) mutate these arrays in-place from thread 0 of the walk kernel.

Design notes
------------
- Branch score: s = sqrt(A - 2B + C_ref).  A = sum(l_v^2), B = sum(l_v * r_v)
  where r_v = reference branch length for the split at v (looked up from
  d_ref_hashes/d_ref_lengths at init; updated on topology changes).
  Ref: hifuku.metric, kuhner1994branch.
- Incremental updates: branch_slide O(1), branch_scale O(1), NNI O(n) DFS,
  SPR O(n^2) full recompute.
- node_order[m, i, :] = [node, lc, rc] in post-order.  Rebuilt by DFS after NNI
  (to handle the case where the changed node is internal) and SPR.
- node_order_pos[m, v] = i such that node_order[m, i, 0] == v; O(1) lookup.
- Per-walker scratch arrays in device global memory for the tree walks,
  sized with the tree rather than at compile time.

The state also carries partials, P_mat, log_scale, log_L, and scratch arrays.
The walk kernel runs a full Felsenstein into scratch each step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numba
import numpy as np
from numba import cuda
from numba.cuda.random import (
    create_xoroshiro128p_states,
    xoroshiro128p_next,
)

from hifuku.alignment import Alignment
from hifuku.pruning import _tip_partials_dna, _tip_partials_aa
from hifuku.constants import (
    _BOX_MULLER_U_FLOOR,
    _UNIT_FLOAT32_SCALE,
    _MIN_SPLIT_EDGE,
    _RESCALE_THRESHOLD,
    _SITE_L_FLOOR,
)
from hifuku.metric import (
    build_split_ref, init_ref_len_by_node, compute_A, compute_B,
    update_A_branch_device, update_B_branch_device, update_scale_device,
    update_nni_b3_device,
    lookup_ref_len_device, fill_clade_xor_device,
)
from hifuku.substitution import EigenDecomp
from hifuku.tree_io import HifukuTree


# ---------------------------------------------------------------------------
# Host-side helpers (used only during initialization)

def chain_bytes_per_walker(n_leaves: int, n_patterns: int, n_states: int) -> int:
    """Device memory one walker needs for a tree of this size.

    The Felsenstein partials dominate. A walker holds them twice, once for the
    tree it carries and once as scratch for the tree it proposes, and each copy
    holds one float32 per node, state and pattern. The transition matrices add
    one float32 per node and state pair. The per-node index and scratch arrays
    are small beside those.
    """
    n_nodes = 2 * n_leaves - 1
    partials = 2 * n_nodes * n_states * n_patterns * 4
    p_mat = n_nodes * n_states * n_states * 4
    per_node = n_nodes * 64          # index, reference-length and scratch rows
    return partials + p_mat + per_node


def max_supported_leaf_count(free_bytes: int, n_walkers: int, n_patterns: int,
                             n_states: int, headroom: float = 0.8) -> int:
    """Largest leaf count that fits in *free_bytes* of device memory.

    The cost of a walker grows with the leaf count, so this inverts
    :func:`chain_bytes_per_walker`. ``headroom`` leaves room for the archive and
    the candidate buffers, which do not grow with the tree.
    """
    budget = int(free_bytes * headroom) // max(1, n_walkers)
    lo, hi = 4, 1 << 22
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if chain_bytes_per_walker(mid, n_patterns, n_states) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def require_supported_leaf_count(n_leaves: int, free_bytes: int, n_walkers: int,
                                 n_patterns: int, n_states: int) -> None:
    """
    Check that the device holds this many walkers over a tree of this size.

    The limit is the memory of the device the survey runs on. Nothing in the
    kernels fixes a leaf count, because every per-walker buffer is allocated
    with the tree.

    Parameters
    ----------
    n_leaves : int
        Leaf count of the tree the caller wants to survey.
    free_bytes : int
        Free device memory at the time of the call.
    n_walkers, n_patterns, n_states : int
        Shape of the run, which sets what one walker costs.

    Raises
    ------
    ValueError
        If the run does not fit, with the leaf count and the walker count that
        would.
    """
    need = chain_bytes_per_walker(n_leaves, n_patterns, n_states) * n_walkers
    if need <= int(free_bytes * 0.8):
        return
    fits = max_supported_leaf_count(free_bytes, n_walkers, n_patterns, n_states)
    per = chain_bytes_per_walker(n_leaves, n_patterns, n_states)
    walkers_that_fit = max(1, int(free_bytes * 0.8) // max(1, per))
    raise ValueError(
        f"this run needs {need / 2**30:.1f} GiB of device memory and the device "
        f"has {free_bytes / 2**30:.1f} GiB free. The run is {n_walkers} walkers "
        f"over {n_leaves} taxa at {n_patterns} patterns. This device holds "
        f"{fits} taxa at that walker count, or {walkers_that_fit} walkers at "
        f"this taxon count. Lower n_walkers, use fewer taxa, or run the survey "
        f"on the host engine with device='cpu'.")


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
    # Clamped as p_t() clamps: the reconstruction can round an entry whose exact
    # value is zero below it, and a negative probability becomes NaN at log().
    P_mat[:n_branches] = np.maximum(P_all, 0.0).astype(np.float32)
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
    threshold = np.float32(_RESCALE_THRESHOLD)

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
    site_logL = np.log(np.maximum(site_L.astype(np.float64), _SITE_L_FLOOR)) + log_scale
    log_L = float(np.dot(weights.astype(np.float64), site_logL))

    return partials, log_scale, log_L


# ---------------------------------------------------------------------------
# RNG device functions
#
# The generator is xoroshiro128+ from numba.cuda.random, which advances the
# state in place: a draw reads and writes ``states[m]`` rather than carrying
# the pair of words through the call.  create_xoroshiro128p_states seeds walker
# m with the state of walker m-1 advanced 2**64 steps, so the walkers hold
# disjoint stretches of one sequence and no two of them repeat each other's
# draws.  Ref: blackman2021scrambled.
#
# The conversion to float32 is written here rather than taken from
# xoroshiro128p_uniform_float32, which converts through float64 and then
# narrows, and returns exactly 1.0 for a draw at or above 2**64 - 2**39, about
# one in 3.4e7.  Taking the top 24 bits, the width of a float32 significand,
# gives a largest value of (2**24 - 1) * 2**-24, the largest float32 below one,
# so the half-open range holds for every draw.  The high bits are also the ones
# to take from an additive scrambler, whose low bits are weak.
# Ref: goualard2022drawing, blackman2021scrambled.

@cuda.jit(device=True)
def _uniform_float(states, m):
    """Draw a float32 uniform in [0, 1) and advance walker ``m``."""
    r = xoroshiro128p_next(states, m)
    return numba.float32(r >> numba.uint64(40)) * numba.float32(_UNIT_FLOAT32_SCALE)


@cuda.jit(device=True)
def _normal_float(states, m):
    """Draw a float32 Normal(0, 1) by Box-Muller and advance walker ``m``."""
    u1 = _uniform_float(states, m)
    u2 = _uniform_float(states, m)
    if u1 < numba.float32(_BOX_MULLER_U_FLOOR):
        u1 = numba.float32(_BOX_MULLER_U_FLOOR)
    r = math.sqrt(-2.0 * math.log(numba.float64(u1)))
    return numba.float32(r) * numba.float32(math.cos(2.0 * math.pi * numba.float64(u2)))


# ---------------------------------------------------------------------------
# NNI device function


# ---------------------------------------------------------------------------
# Branch slide device function


# ---------------------------------------------------------------------------
# Branch scale device function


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
    nd_stack,               # int32 (M, n_nodes) scratch
    ph_stack,               # int32 (M, n_nodes) scratch
) -> None:
    """
    Rebuild node_order and node_order_pos for chain m by iterative DFS post-order.
    Thread 0 only. Required after an accepted SPR because SPR breaks the quarimo
    index property (parent_index > child_index) by repurposing prune_par's slot.

    The two stacks are scratch of shape ``(M, n_nodes)``, one row per walker.
    A binary tree pushes each node once to descend and once to emit, so the
    stack never holds more entries than the tree holds nodes. Sizing the rows
    with the tree lets the walk take a tree of any size the device can store.
    """
    root = numba.int32(n_nodes - 1)
    nd_stack[m, 0] = root
    ph_stack[m, 0] = numba.int32(0)
    sp = numba.int32(1)
    row = numba.int32(0)

    while sp > numba.int32(0):
        sp -= numba.int32(1)
        nd = nd_stack[m, sp]
        ph = ph_stack[m, sp]
        if ph == numba.int32(1):
            node_order[m, row, 0] = nd
            node_order[m, row, 1] = left_child[m, nd]
            node_order[m, row, 2] = right_child[m, nd]
            node_order_pos[m, nd] = row
            row += numba.int32(1)
        else:
            # Push self back as ready-to-emit, then children (right before left
            # so that left is popped first, giving left-first post-order).
            nd_stack[m, sp] = nd
            ph_stack[m, sp] = numba.int32(1)
            sp += numba.int32(1)
            rc_nd = right_child[m, nd]
            lc_nd = left_child[m, nd]
            if rc_nd >= n_leaves:
                nd_stack[m, sp] = rc_nd
                ph_stack[m, sp] = numba.int32(0)
                sp += numba.int32(1)
            if lc_nd >= n_leaves:
                nd_stack[m, sp] = lc_nd
                ph_stack[m, sp] = numba.int32(0)
                sp += numba.int32(1)


# ---------------------------------------------------------------------------
# SPR device function


# ---------------------------------------------------------------------------
# 2D three-anchor device functions
#
# These parallel the 1D functions above but maintain B1, B2, B3 (float32,
# one per CBS anchor) instead of a single B (float64).  The fused traversal
# computes each node's clade hash once and looks it up in all three tables.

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
    dfs_nd,                 # int32   (M, n_nodes) scratch
    dfs_ph,                 # int32   (M, n_nodes) scratch
    clade_xor,              # uint64  (M, n_nodes) scratch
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
        n_leaves, n_nodes_2d, dfs_nd, dfs_ph,
    )

    n_internal = n_leaves - numba.int32(1)
    for kk in range(n_leaves):
        subtree_leaf_cnt[m, kk] = numba.int32(1)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    # One sweep gives every clade XOR, and the edge above u keys its split from
    # that table.  The order was rebuilt above, so the sweep reads a fresh tree.
    fill_clade_xor_device(m, node_order, n_leaves, n_nodes_2d, leaf_global_idx,
                          clade_xor)
    full_xor = clade_xor[m, n_nodes_2d - numba.int32(1)]
    cx_u = clade_xor[m, u]
    comp_u = numba.uint64(full_xor) ^ cx_u
    h_u = cx_u if cx_u < comp_u else comp_u

    l_u = numba.float32(edge_len[m, u])
    update_nni_b3_device(
        m, u, l_u,
        B1, B2, B3,
        ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
        h_u,
        d_ref_hashes_1, d_ref_lengths_1,
        d_ref_hashes_2, d_ref_lengths_2,
        d_ref_hashes_3, d_ref_lengths_3,
        n_ref,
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
def _is_below_device(m, node, ancestor, parent) -> bool:
    """True when ``node`` lies in the subtree rooted at ``ancestor``."""
    k = parent[m, node]
    while k != numba.int32(-1):
        if k == ancestor:
            return True
        k = parent[m, k]
    return False


@cuda.jit(device=True)
def _prunable_device(m, v, parent, subtree_leaf_cnt, n_leaves) -> bool:
    """True when ``v`` names an edge this representation can detach.

    The rule is the host's: the node needs a parent, which excludes the root,
    and its subtree must leave at least two leaves behind.  What remains has to
    hold a graft edge, and a single leaf holds none.

    A child of the root satisfies this, and detaching one leaves the root with
    a single child.  ``spr_device_2d`` handles that by promoting the sibling
    into the root slot, so the two engines offer the same prune edges.
    """
    p = parent[m, v]
    if p == numba.int32(-1):
        return False
    return subtree_leaf_cnt[m, v] <= n_leaves - numba.int32(2)


@cuda.jit(device=True)
def _select_prune_device(m, u, parent, subtree_leaf_cnt, n_leaves,
                         n_nodes) -> numba.int32:
    """Return the ``u``-th prunable node, drawn uniformly.  -1 when none is.

    Two passes: one to count, one to reach the chosen index.  Selecting among
    the valid nodes is what makes the draw uniform over them.  Drawing a node
    index and rejecting an invalid one instead weights each prune by the number
    of grafts it admits, which favors a small pruned subtree.

    The scan runs in ascending node index, so that is the order an index names.
    The host scans its edges in DFS pre-order, so one draw names a different
    edge on each engine.  Only the distribution has to agree.
    """
    n_valid = numba.int32(0)
    for v in range(n_nodes):
        if _prunable_device(m, numba.int32(v), parent, subtree_leaf_cnt, n_leaves):
            n_valid += numba.int32(1)
    if n_valid == numba.int32(0):
        return numba.int32(-1)
    target = numba.int32(numba.float32(n_valid) * u)
    if target >= n_valid:
        target = n_valid - numba.int32(1)
    seen = numba.int32(0)
    for v in range(n_nodes):
        if _prunable_device(m, numba.int32(v), parent, subtree_leaf_cnt, n_leaves):
            if seen == target:
                return numba.int32(v)
            seen += numba.int32(1)
    return numba.int32(-1)


@cuda.jit(device=True)
def _mark_pruned_subtree_device(m, prune_node, node_order, left_child,
                                right_child, n_nodes, below) -> None:
    """Set ``below[m, v]`` to 1 for each node inside the subtree of *prune_node*.

    A node lies inside that subtree when its parent is *prune_node* or when its
    parent lies inside it.  Reading ``node_order`` backward gives the internal
    nodes with each parent before its children, so one pass carries the answer
    from the root down to every node.  ``prune_node`` itself holds 0, because
    the test asks which nodes it holds rather than whether it holds itself.

    The cost is the node count.  Testing each node on its own by walking up to
    the root costs the depth of the tree, which over every node is the node
    count times the depth.

    ``below`` is scratch of shape ``(M, n_nodes)``, one row per walker.
    Thread 0 only.
    """
    for v in range(n_nodes):
        below[m, v] = numba.int32(0)
    for i in range(node_order.shape[1] - 1, -1, -1):
        v = numba.int32(node_order[m, i, 0])
        lc = numba.int32(node_order[m, i, 1])
        rc = numba.int32(node_order[m, i, 2])
        if v == prune_node or below[m, v] == numba.int32(1):
            flag = numba.int32(1)
        else:
            flag = numba.int32(0)
        below[m, lc] = flag
        below[m, rc] = flag


@cuda.jit(device=True)
def _select_graft_marked_device(m, u, prune_node, parent, below,
                                n_nodes) -> numba.int32:
    """Return the ``u``-th graft edge, reading a marked pruned subtree.

    The edges this accepts are those of :func:`_select_graft_device`, and the
    scan runs in the same ascending node order, so one draw names the same
    edge.  ``below`` comes from :func:`_mark_pruned_subtree_device`.
    """
    prune_par = parent[m, prune_node]
    prune_par_is_root = parent[m, prune_par] == numba.int32(-1)
    n_valid = numba.int32(0)
    for g in range(n_nodes):
        gi = numba.int32(g)
        if parent[m, gi] == numba.int32(-1):
            continue
        if gi == prune_node or gi == prune_par:
            continue
        if prune_par_is_root and parent[m, gi] == prune_par:
            continue
        if below[m, gi] == numba.int32(1):
            continue
        n_valid += numba.int32(1)
    if n_valid == numba.int32(0):
        return numba.int32(-1)
    target = numba.int32(numba.float32(n_valid) * u)
    if target >= n_valid:
        target = n_valid - numba.int32(1)
    seen = numba.int32(0)
    for g in range(n_nodes):
        gi = numba.int32(g)
        if parent[m, gi] == numba.int32(-1):
            continue
        if gi == prune_node or gi == prune_par:
            continue
        if prune_par_is_root and parent[m, gi] == prune_par:
            continue
        if below[m, gi] == numba.int32(1):
            continue
        if seen == target:
            return gi
        seen += numba.int32(1)
    return numba.int32(-1)


@cuda.jit(device=True)
def _select_graft_device(m, u, prune_node, parent, n_nodes) -> numba.int32:
    """Return the ``u``-th graft edge of the tree left after the prune.

    An edge is available when its child is not the root, is neither the pruned
    node nor its parent, and does not lie inside the pruned subtree.  These are
    the conditions ``spr_device_2d`` tests, so every selection it returns is one
    that move accepts.

    Pruning a child of the root is the one case that needs more.  The sibling
    is promoted to root, and a root has no edge above it, so the sibling is not
    a graft target.  The host reaches the same set, because it collects graft
    edges from the promoted survivor and no edge names the survivor.
    """
    prune_par = parent[m, prune_node]
    prune_par_is_root = parent[m, prune_par] == numba.int32(-1)
    n_valid = numba.int32(0)
    for g in range(n_nodes):
        gi = numba.int32(g)
        if parent[m, gi] == numba.int32(-1):
            continue
        if gi == prune_node or gi == prune_par:
            continue
        if prune_par_is_root and parent[m, gi] == prune_par:
            continue
        if _is_below_device(m, gi, prune_node, parent):
            continue
        n_valid += numba.int32(1)
    if n_valid == numba.int32(0):
        return numba.int32(-1)
    target = numba.int32(numba.float32(n_valid) * u)
    if target >= n_valid:
        target = n_valid - numba.int32(1)
    seen = numba.int32(0)
    for g in range(n_nodes):
        gi = numba.int32(g)
        if parent[m, gi] == numba.int32(-1):
            continue
        if gi == prune_node or gi == prune_par:
            continue
        if prune_par_is_root and parent[m, gi] == prune_par:
            continue
        if _is_below_device(m, gi, prune_node, parent):
            continue
        if seen == target:
            return gi
        seen += numba.int32(1)
    return numba.int32(-1)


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
    clade_xor,              # uint64  (M, n_nodes) scratch
    dfs_nd,                 # int32   (M, n_nodes) scratch
    dfs_ph,                 # int32   (M, n_nodes) scratch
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

    prune_par_is_root = prune_gpar == numba.int32(-1)
    if prune_par_is_root:
        # Detaching leaves the root holding one child, so the sibling is
        # promoted.  It needs two leaves of its own to hold a graft edge, and
        # it has no edge above it once it is the root.
        if prune_sib < n_leaves:
            return numba.float64(-math.inf)
        if graft_child == prune_sib:
            return numba.float64(-math.inf)

    e_pp = numba.float64(edge_len[m, prune_par])
    e_ps = numba.float64(edge_len[m, prune_sib])
    graft_par = parent[m, graft_child]
    e_gc = numba.float64(edge_len[m, graft_child])

    if prune_par_is_root:
        # The root keeps its slot, which every loop over non-root nodes
        # depends on, so the sibling is moved into it and the slot the
        # sibling leaves becomes the node the graft edge splits into.
        sib_l = left_child[m, prune_sib]
        sib_r = right_child[m, prune_sib]
        left_child[m, prune_par] = sib_l
        right_child[m, prune_par] = sib_r
        parent[m, sib_l] = prune_par
        parent[m, sib_r] = prune_par
        edge_len[m, prune_par] = numba.float32(0.0)
        new_node = prune_sib
        if graft_par == prune_sib:
            actual_graft_par = prune_par
        else:
            actual_graft_par = graft_par
        e_gc_split = e_gc
    else:
        if left_child[m, prune_gpar] == prune_par:
            left_child[m, prune_gpar] = prune_sib
        else:
            right_child[m, prune_gpar] = prune_sib
        parent[m, prune_sib] = prune_gpar
        edge_len[m, prune_sib] = numba.float32(e_pp + e_ps)
        new_node = prune_par
        if graft_par == prune_par:
            actual_graft_par = prune_gpar
        else:
            actual_graft_par = graft_par
        if graft_child == prune_sib:
            e_gc_split = e_pp + e_ps
        else:
            e_gc_split = e_gc

    half = e_gc_split * numba.float64(0.5)
    if half < numba.float64(_MIN_SPLIT_EDGE):
        half = numba.float64(_MIN_SPLIT_EDGE)
    edge_len[m, graft_child] = numba.float32(half)
    edge_len[m, new_node] = numba.float32(half)
    left_child[m, new_node] = graft_child
    right_child[m, new_node] = prune_node
    parent[m, new_node] = actual_graft_par
    parent[m, graft_child] = new_node
    parent[m, prune_node] = new_node
    if left_child[m, actual_graft_par] == graft_child:
        left_child[m, actual_graft_par] = new_node
    else:
        right_child[m, actual_graft_par] = new_node

    _rebuild_node_order_dfs_device(
        m, left_child, right_child, node_order, node_order_pos, n_leaves, n_nodes,
        dfs_nd, dfs_ph,
    )

    n_internal = numba.int32(n_nodes - n_leaves)
    for kk in range(n_leaves):
        subtree_leaf_cnt[m, kk] = numba.int32(1)
    for ii in range(n_internal):
        nd = numba.int32(node_order[m, ii, 0])
        lc = numba.int32(node_order[m, ii, 1])
        rc = numba.int32(node_order[m, ii, 2])
        subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    # One post-order sweep gives every node's clade XOR, so each split key below
    # is a table read rather than a descent of that node's subtree.
    fill_clade_xor_device(m, node_order, n_leaves, n_nodes, leaf_global_idx,
                          clade_xor)
    full_xor = clade_xor[m, numba.int32(n_nodes) - numba.int32(1)]

    # Fused full recompute: one split key per node, three anchor lookups.
    A_new = numba.float64(0.0)
    B1_new = numba.float64(0.0)
    B2_new = numba.float64(0.0)
    B3_new = numba.float64(0.0)
    n_nm1 = numba.int32(n_nodes - numba.int32(1))
    for v in range(n_nm1):
        l_v = numba.float64(edge_len[m, v])
        A_new = A_new + l_v * l_v
        _cx = clade_xor[m, v]
        _comp = numba.uint64(full_xor) ^ _cx
        h_v = _cx if _cx < _comp else _comp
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

    Holds three anchor distances per chain (A, B1, B2, B3, and per-anchor ref tables).
    B1, B2, B3 are stored as separate contiguous float32 arrays so that a
    round where all M chains update Bk is stride-1 coalesced.  A remains
    float64 and is anchor-independent.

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

    rng_state: object           # xoroshiro128p_dtype (M,)
    leaf_global_idx: object     # int32   (n_leaves,)
    # Scratch for the post-order clade sweep, one row per walker.  The sweep
    # fills it, and the split keys of that chain read it.
    clade_xor: object           # uint64  (M, n_nodes)
    # Scratch marking the subtree a prune-regraft detached, one row per walker.
    # The graft selection reads it to skip the edges inside that subtree.
    graft_below: object         # int32   (M, n_nodes)
    # Two stacks for the post-order rebuild, one row per walker.  A binary tree
    # never stacks more entries than it holds nodes.
    dfs_nd: object              # int32   (M, n_nodes)
    dfs_ph: object              # int32   (M, n_nodes)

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
    global_seed : reproducible RNG seed.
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

    # One state per walker, each 2**64 steps ahead of the last, so the walkers
    # cannot draw into one another however long the survey runs.
    d_rng = create_xoroshiro128p_states(M, seed=global_seed)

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
        rng_state=d_rng,
        leaf_global_idx=cuda.to_device(glidx),
        clade_xor=cuda.to_device(np.zeros((M, n_nodes), dtype=np.uint64)),
        graft_below=cuda.to_device(np.zeros((M, n_nodes), dtype=np.int32)),
        dfs_nd=cuda.to_device(np.zeros((M, n_nodes), dtype=np.int32)),
        dfs_ph=cuda.to_device(np.zeros((M, n_nodes), dtype=np.int32)),
        **fels_kwargs,
    )
