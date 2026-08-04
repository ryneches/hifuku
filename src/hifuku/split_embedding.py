"""
Clade branch score (CBS) embedding and collective variable.

Each non-root node v in a rooted binary tree defines a CLADE: the sorted set
of leaf indices in its subtree.  The CBS distance from tree T to reference
tree T_ref is

    d_CBS(T, T_ref)^2  =  A - 2B + C_ref

where

    A     = sum_v  l_v(T)^2
    B     = sum_{v: clade_match}  l_v(T) * l_v(T_ref)
    C_ref = sum_v  l_v(T_ref)^2   (constant per run)

and the sums are over all n_nodes - 1 non-root nodes.  l_v(T_ref) = 0 when
clade(v, T) is absent from T_ref.

Root convention
---------------
A rooted binary tree representing an unrooted phylogeny places the virtual
root on an internal edge, splitting it into two edges (one per root child).
Each root child therefore defines its own clade.  All chains share the same
virtual root, so clades are compared consistently across the run.

NNI at node u changes the leaf membership of subtree(u) and no other
subtree: the rearranged node's sibling and parent gain or lose leaves as
subtrees are swapped, but each of those nodes' total descendant leaf sets
is preserved.  Therefore only one clade changes per NNI.

Clade identity
--------------
A clade is represented by the FNV-64 hash of its sorted leaf-index array.
The reference table is an array of (clade_hash: uint64, ref_len: float32)
pairs sorted by hash, enabling O(log n) binary-search lookup on the GPU.

Incremental update rules (thread 0 in kstep_kernel)
----------------------------------------------------
    branch_slide (leaf k, delta = new_l - old_l):
        A += new_l^2 - old_l^2
        B += delta * ref_len_by_node[m, k]

    branch_scale (all edges * c):
        A *= c^2;  B *= c

    NNI (node u, edge length l_u):
        old_r = ref_len_by_node[m, u]
        new_r = lookup(clade_hash(u, new_topology), ref_table)
        B    += l_u * (new_r - old_r)
        ref_len_by_node[m, u] = new_r
        (A unchanged: l_u does not change during an NNI move)

Hifuku node layout: quarimo (Ref: quarimo).

Ref: kuhner1994branch (branch score distance; equation 1 and rooted extension).
Ref: robinson1981rf (dT topology score; special case of branch score).
Ref: billera2001bhv (BHV tree space; ambient bipartition embedding).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np
from numba import cuda

from hifuku.constants import _MAX_LEAVES
from hifuku.tree_io import HifukuTree


# ---------------------------------------------------------------------------
# FNV-64 constants

_FNV_OFFSET: int = 14695981039346656037
_FNV_PRIME: int = 1099511628211


# ---------------------------------------------------------------------------
# Host-side: clade identity

def _collect_subtree_leaves(
    v: int,
    left_child: np.ndarray,
    right_child: np.ndarray,
    n_leaves: int,
) -> list[int]:
    """Return sorted list of leaf indices in the subtree of node v."""
    stack = [v]
    leaves: list[int] = []
    while stack:
        node = stack.pop()
        if node < n_leaves:
            leaves.append(node)
        else:
            lc = int(left_child[node])
            rc = int(right_child[node])
            if lc >= 0:
                stack.append(lc)
            if rc >= 0:
                stack.append(rc)
    return sorted(leaves)


def _fnv64(leaf_indices: list[int]) -> int:
    """FNV-1a 64-bit hash of a sequence of leaf indices."""
    h = _FNV_OFFSET
    for idx in leaf_indices:
        h = ((h ^ idx) * _FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def clade_hash(tree: HifukuTree, v: int) -> int:
    """
    64-bit hash identifying the clade at node v using global taxon indices.

    Uses ``tree.global_leaf_indices`` so that the same biological clade
    (same set of taxon labels) produces the same hash regardless of which
    gene's tree it appears in.  ``tree.global_leaf_indices`` must be set
    (i.e. the tree must have been built via ``read_tree``).
    """
    if tree.global_leaf_indices is None:
        raise ValueError(
            "clade_hash requires global_leaf_indices; use read_tree to build the tree."
        )
    if v < tree.n_leaves:
        return _fnv64([int(tree.global_leaf_indices[v])])
    local_leaves = _collect_subtree_leaves(v, tree.left_child, tree.right_child, tree.n_leaves)
    global_leaves = sorted(int(tree.global_leaf_indices[l]) for l in local_leaves)
    return _fnv64(global_leaves)


# ---------------------------------------------------------------------------
# Host-side: SplitRef (reference data for one run)

@dataclass
class SplitRef:
    """
    Precomputed reference data for the CBS embedding.

    Attributes
    ----------
    n_nodes : int
        Total nodes in the reference tree (2 * n_leaves - 1).
    n_leaves : int
        Leaf count of the reference tree.
    ref_hashes : np.ndarray
        uint64, shape (n_nodes - 1,), sorted ascending.  One entry per
        non-root node of the reference tree.
    ref_lengths : np.ndarray
        float32, shape (n_nodes - 1,).  ref_lengths[i] is the reference
        branch length for the clade with hash ref_hashes[i].
    C : float
        sum(ref_lengths^2).  Constant term in the CV formula.
    """
    n_nodes: int
    n_leaves: int
    ref_hashes: np.ndarray   # uint64 (n_nodes - 1,) sorted
    ref_lengths: np.ndarray  # float32 (n_nodes - 1,)
    C: float


def build_split_ref(tree: HifukuTree) -> SplitRef:
    """
    Build reference data from the reference (anchor) tree.

    Parameters
    ----------
    tree : HifukuTree
        Reference tree in quarimo layout.

    Returns
    -------
    SplitRef
        Sorted hash table of (clade_hash, reference_length) pairs.
    """
    n = tree.n_nodes
    n_entries = n - 1  # all nodes except root

    hashes = np.empty(n_entries, dtype=np.uint64)
    lengths = np.empty(n_entries, dtype=np.float32)

    for v in range(n_entries):
        h = clade_hash(tree, v)
        el = float(tree.edge_len[v])
        hashes[v] = np.uint64(h)
        lengths[v] = np.float32(el if math.isfinite(el) else 0.0)

    order = np.argsort(hashes, kind="stable")
    hashes = hashes[order]
    lengths = lengths[order]

    C = float(np.dot(lengths.astype(np.float64), lengths.astype(np.float64)))

    return SplitRef(
        n_nodes=n,
        n_leaves=tree.n_leaves,
        ref_hashes=hashes,
        ref_lengths=lengths,
        C=C,
    )


# ---------------------------------------------------------------------------
# Host-side: per-chain initialization helpers

def init_ref_len_by_node(tree: HifukuTree, ref: SplitRef) -> np.ndarray:
    """
    Compute ref_len_by_node for a chain tree against a reference.

    Returns float32 (n_nodes,).  Entry v is the reference branch length for
    the clade at edge v (0.0 if the clade is absent from the reference).
    Root entry is 0.0 (root has no edge).

    Parameters
    ----------
    tree : HifukuTree
        The chain's starting tree (same topology as reference tree).
    ref  : SplitRef
        Reference data built from the anchor tree.
    """
    n = tree.n_nodes
    out = np.zeros(n, dtype=np.float32)
    for v in range(n - 1):
        h = np.uint64(clade_hash(tree, v))
        idx = _host_lookup(h, ref.ref_hashes)
        if idx >= 0:
            out[v] = ref.ref_lengths[idx]
    return out


def compute_shared(tree: HifukuTree, ref: SplitRef) -> int:
    """Count the tree's splits that are also in the reference.

    Counts the non-root nodes v of ``tree`` whose clade hash is found in ``ref``,
    reusing the same lookup as ``init_ref_len_by_node``.  Leaf splits match for
    any tree on the same taxa, so they cancel out of the Robinson-Foulds count
    derived from this: RF = (n1 - 1) + (n2 - 1) - 2 * shared.
    """
    shared = 0
    for v in range(tree.n_nodes - 1):
        h = np.uint64(clade_hash(tree, v))
        if _host_lookup(h, ref.ref_hashes) >= 0:
            shared += 1
    return shared


def compute_A(tree: HifukuTree) -> float:
    """A = sum(edge_len[v]^2) for all non-root nodes v."""
    A = 0.0
    for v in range(tree.n_nodes - 1):
        el = float(tree.edge_len[v])
        if math.isfinite(el):
            A += el * el
    return A


def compute_B(tree: HifukuTree, ref_len_by_node: np.ndarray) -> float:
    """B = sum(edge_len[v] * ref_len_by_node[v]) for all non-root nodes v."""
    B = 0.0
    for v in range(tree.n_nodes - 1):
        el = float(tree.edge_len[v])
        if math.isfinite(el):
            B += el * float(ref_len_by_node[v])
    return B


def cv_from_scalars(A: float, B: float, C: float) -> float:
    """s = sqrt(max(0, A - 2B + C))."""
    sq = A - 2.0 * B + C
    return math.sqrt(sq) if sq > 0.0 else 0.0


# ---------------------------------------------------------------------------
# Host-side: binary search (mirrors GPU lookup)

def _host_lookup(h: np.uint64, ref_hashes: np.ndarray) -> int:
    """
    Binary search for h in sorted ref_hashes.  Returns index or -1.
    """
    lo, hi = 0, len(ref_hashes) - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = ref_hashes[mid]
        if v == h:
            return mid
        elif v < h:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


# ---------------------------------------------------------------------------
# GPU device functions

@cuda.jit(device=True)
def lookup_ref_len_device(
    h: numba.uint64,
    ref_hashes,       # uint64 (n_ref,)
    ref_lengths,      # float32 (n_ref,)
    n_ref: numba.int32,
) -> numba.float32:
    """
    Binary search for hash h in ref_hashes.  Returns ref_lengths[idx] or 0.

    ref_hashes must be sorted ascending.  Thread 0 only.
    """
    lo = numba.int32(0)
    hi = numba.int32(n_ref) - numba.int32(1)
    while lo <= hi:
        mid = numba.int32((numba.int32(lo) + numba.int32(hi)) >> numba.int32(1))
        v = numba.uint64(ref_hashes[mid])
        if v == h:
            return ref_lengths[mid]
        elif v < h:
            lo = mid + numba.int32(1)
        else:
            hi = mid - numba.int32(1)
    return numba.float32(0.0)


@cuda.jit(device=True)
def clade_hash_device(
    v: numba.int32,
    m: numba.int32,
    left_child,        # int32 (M, n_nodes)
    right_child,       # int32 (M, n_nodes)
    n_leaves: numba.int32,
    leaf_global_idx,   # int32 (n_leaves,) — global TaxonTable index per leaf
) -> numba.uint64:
    """
    Compute the clade hash for non-root node v in chain m.

    Performs an iterative DFS to collect the sorted global-taxon-index set of
    subtree(v), then hashes with FNV-64.  Uses ``leaf_global_idx`` so the
    same biological clade always produces the same hash regardless of which
    gene's local leaf numbering is in use.  Thread 0 only.

    Uses two cuda.local.array buffers of size _MAX_LEAVES.
    """
    dfs_stack = cuda.local.array(_MAX_LEAVES, numba.int32)
    leaf_buf  = cuda.local.array(_MAX_LEAVES, numba.int32)

    leaf_cnt = numba.int32(0)
    top = numba.int32(0)
    dfs_stack[0] = v
    top = numba.int32(1)

    while top > numba.int32(0):
        top -= numba.int32(1)
        node = numba.int32(dfs_stack[top])
        if node < n_leaves:
            leaf_buf[leaf_cnt] = leaf_global_idx[node]
            leaf_cnt += numba.int32(1)
        else:
            lc = numba.int32(left_child[m, node])
            rc = numba.int32(right_child[m, node])
            if lc >= numba.int32(0) and top < numba.int32(_MAX_LEAVES - 1):
                dfs_stack[top] = lc
                top += numba.int32(1)
            if rc >= numba.int32(0) and top < numba.int32(_MAX_LEAVES - 1):
                dfs_stack[top] = rc
                top += numba.int32(1)

    # Insertion sort (fast for small n, in-place)
    for i in range(numba.int32(1), leaf_cnt):
        key = numba.int32(leaf_buf[i])
        j = i - numba.int32(1)
        while j >= numba.int32(0) and leaf_buf[j] > key:
            leaf_buf[j + numba.int32(1)] = leaf_buf[j]
            j -= numba.int32(1)
        leaf_buf[j + numba.int32(1)] = key

    # FNV-1a 64-bit hash
    h = numba.uint64(14695981039346656037)
    prime = numba.uint64(1099511628211)
    for i in range(leaf_cnt):
        h = numba.uint64((h ^ numba.uint64(leaf_buf[i])) * prime)
    return h


@cuda.jit(device=True)
def update_A_branch_device(
    A: numba.float64,
    old_l: numba.float64,
    new_l: numba.float64,
) -> numba.float64:
    """Update A after a single branch length changes from old_l to new_l."""
    return A + new_l * new_l - old_l * old_l


@cuda.jit(device=True)
def update_B_branch_device(
    B: numba.float64,
    delta_l: numba.float64,
    ref_l: numba.float32,
) -> numba.float64:
    """Update B after a branch changes by delta_l = new_l - old_l."""
    return B + delta_l * numba.float64(ref_l)


@cuda.jit(device=True)
def update_scale_device(
    A: numba.float64,
    B: numba.float64,
    c: numba.float64,
) -> tuple:
    """
    Update A and B after all branch lengths scale by factor c.

    Returns (new_A, new_B).
    """
    return A * c * c, B * c


@cuda.jit(device=True)
def update_nni_b_device(
    m: numba.int32,
    u: numba.int32,             # rearranged node
    l_u: numba.float32,         # current edge length at u (unchanged by NNI)
    B,                          # float64 (M,) — updated in-place
    ref_len_by_node,            # float32 (M, n_nodes) — updated in-place
    left_child,                 # int32 (M, n_nodes)
    right_child,                # int32 (M, n_nodes)
    ref_hashes,                 # uint64 (n_ref,)
    ref_lengths,                # float32 (n_ref,)
    n_ref: numba.int32,
    n_leaves: numba.int32,
    leaf_global_idx,            # int32 (n_leaves,) — global TaxonTable index per leaf
):
    """
    Update B and ref_len_by_node[m, u] after NNI at node u.

    The clade at u changes; all other clades are unaffected.  Thread 0 only.
    """
    old_r = numba.float32(ref_len_by_node[m, u])
    h = clade_hash_device(u, m, left_child, right_child, n_leaves, leaf_global_idx)
    new_r = lookup_ref_len_device(h, ref_hashes, ref_lengths, n_ref)
    B[m] = B[m] + numba.float64(l_u) * (numba.float64(new_r) - numba.float64(old_r))
    ref_len_by_node[m, u] = new_r


@cuda.jit(device=True)
def update_nni_b3_device(
    m: numba.int32,
    u: numba.int32,
    l_u: numba.float32,
    B1,                     # float32 (M,)
    B2,                     # float32 (M,)
    B3,                     # float32 (M,)
    ref_len_by_node_1,      # float32 (M, n_nodes)
    ref_len_by_node_2,      # float32 (M, n_nodes)
    ref_len_by_node_3,      # float32 (M, n_nodes)
    left_child,             # int32   (M, n_nodes)
    right_child,            # int32   (M, n_nodes)
    d_ref_hashes_1,         # uint64  (n_ref,)
    d_ref_lengths_1,        # float32 (n_ref,)
    d_ref_hashes_2,         # uint64  (n_ref,)
    d_ref_lengths_2,        # float32 (n_ref,)
    d_ref_hashes_3,         # uint64  (n_ref,)
    d_ref_lengths_3,        # float32 (n_ref,)
    n_ref: numba.int32,
    n_leaves: numba.int32,
    leaf_global_idx,        # int32   (n_leaves,)
):
    """
    Fused NNI B update for three CBS anchors.  Thread 0 only.

    The split at node u changes after NNI; all other splits are unaffected.
    Computes the clade hash at u once and looks it up in all three anchor
    reference tables, updating B1, B2, B3 and ref_len_by_node_k in a single
    pass.  Cost: one hash + three binary searches instead of three hashes.
    """
    h = clade_hash_device(u, m, left_child, right_child, n_leaves, leaf_global_idx)
    l_u_f64 = numba.float64(l_u)

    old_r1 = numba.float32(ref_len_by_node_1[m, u])
    new_r1 = lookup_ref_len_device(h, d_ref_hashes_1, d_ref_lengths_1, n_ref)
    B1[m] = numba.float32(
        numba.float64(B1[m]) + l_u_f64 * (numba.float64(new_r1) - numba.float64(old_r1))
    )
    ref_len_by_node_1[m, u] = new_r1

    old_r2 = numba.float32(ref_len_by_node_2[m, u])
    new_r2 = lookup_ref_len_device(h, d_ref_hashes_2, d_ref_lengths_2, n_ref)
    B2[m] = numba.float32(
        numba.float64(B2[m]) + l_u_f64 * (numba.float64(new_r2) - numba.float64(old_r2))
    )
    ref_len_by_node_2[m, u] = new_r2

    old_r3 = numba.float32(ref_len_by_node_3[m, u])
    new_r3 = lookup_ref_len_device(h, d_ref_hashes_3, d_ref_lengths_3, n_ref)
    B3[m] = numba.float32(
        numba.float64(B3[m]) + l_u_f64 * (numba.float64(new_r3) - numba.float64(old_r3))
    )
    ref_len_by_node_3[m, u] = new_r3
