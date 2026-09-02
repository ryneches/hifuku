"""Device-side split identity and incremental branch-score updates.

The walk kernel maintains the branch-score scalars A and B, and the per-node
reference lengths, incrementally as moves change the tree.  These device helpers
compute the clade hash on the GPU, look it up in the sorted reference table, and
apply the update rules:

    branch_slide (edge k, delta = new_l - old_l):  A += new_l^2 - old_l^2;  B += delta * ref_len[k]
    branch_scale (all edges * c):                  A *= c^2;  B *= c
    NNI (node u, edge l_u):                         B += l_u * (new_ref_u - old_ref_u)

Ref: kuhner1994branch (branch score; equation 1 and rooted extension).
"""
from __future__ import annotations

import numba
from numba import cuda

from hifuku.constants import _MAX_LEAVES, _BRANCH_SCORE_SNAP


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
def ref_contains_device(
    h: numba.uint64,
    ref_hashes,       # uint64 (n_ref,)
    n_ref: numba.int32,
) -> numba.int32:
    """
    Membership test for hash h in ref_hashes: 1 if present, else 0.

    Binary search over the sorted table.  Unlike ``lookup_ref_len_device``, the
    result does not depend on the stored branch length, so a shared split with a
    zero-length reference edge still counts.  Used for the Robinson-Foulds
    shared-split count.  ref_hashes must be sorted ascending.  Thread 0 only.
    """
    lo = numba.int32(0)
    hi = numba.int32(n_ref) - numba.int32(1)
    while lo <= hi:
        mid = numba.int32((numba.int32(lo) + numba.int32(hi)) >> numba.int32(1))
        v = numba.uint64(ref_hashes[mid])
        if v == h:
            return numba.int32(1)
        elif v < h:
            lo = mid + numba.int32(1)
        else:
            hi = mid - numba.int32(1)
    return numba.int32(0)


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
def _leaf_value_device(g: numba.int32) -> numba.uint64:
    """FNV-64 of a single global leaf index; matches the host _leaf_value."""
    h = numba.uint64(14695981039346656037)
    prime = numba.uint64(1099511628211)
    return numba.uint64((h ^ numba.uint64(g)) * prime)


@cuda.jit(device=True)
def split_key_device(
    v: numba.int32,
    m: numba.int32,
    left_child,        # int32 (M, n_nodes)
    right_child,       # int32 (M, n_nodes)
    n_leaves: numba.int32,
    leaf_global_idx,   # int32 (n_leaves,)
) -> numba.uint64:
    """
    Bipartition key of the edge above node v: min(clade_xor, full_xor ^ clade_xor).

    XOR of the per-leaf values over the leaves below v gives clade_xor; the XOR
    over all leaves gives full_xor.  A clade and its complement key the same, so
    the key does not depend on the root.  Thread 0 only.  Uses one
    cuda.local.array DFS buffer of size _MAX_LEAVES.
    """
    full_xor = numba.uint64(0)
    for i in range(n_leaves):
        full_xor = full_xor ^ _leaf_value_device(numba.int32(leaf_global_idx[i]))

    dfs_stack = cuda.local.array(_MAX_LEAVES, numba.int32)
    top = numba.int32(0)
    dfs_stack[0] = v
    top = numba.int32(1)
    clade_xor = numba.uint64(0)

    while top > numba.int32(0):
        top -= numba.int32(1)
        node = numba.int32(dfs_stack[top])
        if node < n_leaves:
            clade_xor = clade_xor ^ _leaf_value_device(numba.int32(leaf_global_idx[node]))
        else:
            lc = numba.int32(left_child[m, node])
            rc = numba.int32(right_child[m, node])
            if lc >= numba.int32(0) and top < numba.int32(_MAX_LEAVES - 1):
                dfs_stack[top] = lc
                top += numba.int32(1)
            if rc >= numba.int32(0) and top < numba.int32(_MAX_LEAVES - 1):
                dfs_stack[top] = rc
                top += numba.int32(1)

    comp = numba.uint64(full_xor) ^ clade_xor
    return clade_xor if clade_xor < comp else comp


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

    The split at u changes; all other splits are unaffected.  Thread 0 only.
    """
    old_r = numba.float32(ref_len_by_node[m, u])
    h = split_key_device(u, m, left_child, right_child, n_leaves, leaf_global_idx)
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
    Fused NNI B update for three anchors.  Thread 0 only.

    The split at node u changes after NNI; all other splits are unaffected.
    Computes the split key at u once and looks it up in all three anchor
    reference tables, updating B1, B2, B3 and ref_len_by_node_k in a single
    pass.  Cost: one key + three binary searches instead of three keys.
    """
    h = split_key_device(u, m, left_child, right_child, n_leaves, leaf_global_idx)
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


@cuda.jit(device=True)
def shared_counts_device(m, left_child, right_child, n_leaves, n_nodes,
                         leaf_global_idx, rh1, rh2, rh3, n_ref):
    """Per-anchor shared-split counts for chain m: ``(shared1, shared2, shared3)``.

    Loops the non-root edges, keys each by its root-independent split key, and
    tests membership in each anchor's sorted hash table.  The two root-child
    edges are the two halves of one unrooted split and share a key, so the
    second root child is skipped (root-pair dedup); the distinct-split count is
    then 2 n_leaves - 3, matching the reference tables.  Thread 0 only.
    """
    _root = numba.int32(n_nodes) - numba.int32(1)
    _skip = numba.int32(right_child[m, _root])
    c1 = numba.int32(0)
    c2 = numba.int32(0)
    c3 = numba.int32(0)
    for v in range(numba.int32(n_nodes) - numba.int32(1)):
        if numba.int32(v) == _skip:
            continue
        k = split_key_device(
            numba.int32(v), m, left_child, right_child,
            numba.int32(n_leaves), leaf_global_idx,
        )
        c1 += ref_contains_device(k, rh1, numba.int32(n_ref))
        c2 += ref_contains_device(k, rh2, numba.int32(n_ref))
        c3 += ref_contains_device(k, rh3, numba.int32(n_ref))
    return c1, c2, c3


@cuda.jit(device=True)
def fill_clade_xor_device(m, node_order, n_leaves, n_nodes, leaf_global_idx,
                         clade_xor):
    """Fill ``clade_xor[m, v]`` for every node of chain ``m``.

    The entry of a node is the XOR of the per-leaf values below it.  A leaf
    holds its own value, and an internal node holds the XOR of its two
    children, so one post-order pass fills the tree.  ``node_order`` lists the
    internal nodes with each child before its parent and the root last, which
    is that order.

    The cost is linear in the node count.  Reading the same quantity by
    descending each subtree costs the subtree size, which over a whole tree is
    the square of the taxon count.

    The root covers every leaf, so ``clade_xor[m, n_nodes - 1]`` is the whole
    taxon set, the value a split key needs to name a bipartition.

    Thread 0 only.
    """
    for i in range(n_leaves):
        clade_xor[m, i] = _leaf_value_device(numba.int32(leaf_global_idx[i]))
    for i in range(node_order.shape[1]):
        v = numba.int32(node_order[m, i, 0])
        lc = numba.int32(node_order[m, i, 1])
        rc = numba.int32(node_order[m, i, 2])
        clade_xor[m, v] = clade_xor[m, lc] ^ clade_xor[m, rc]


@cuda.jit(device=True)
def shared_counts_sweep_device(m, node_order, left_child, right_child,
                               n_leaves, n_nodes, leaf_global_idx, clade_xor,
                               rh1, rh2, rh3, n_ref):
    """Per-anchor shared-split counts for chain m: ``(shared1, shared2, shared3)``.

    One post-order sweep fills every clade XOR, then each non-root edge keys its
    split from that table and the key is looked up in each anchor's sorted hash
    table.  The counts are those of :func:`shared_counts_device`, which reads
    the same keys by descending each subtree in turn.

    The two root-child edges are the two halves of one unrooted split and share
    a key, so the second root child is skipped (root-pair dedup); the
    distinct-split count is then 2 n_leaves - 3, matching the reference tables.

    ``clade_xor`` is scratch of shape ``(M, n_nodes)``, one row per walker.
    Thread 0 only.
    """
    fill_clade_xor_device(m, node_order, n_leaves, n_nodes, leaf_global_idx,
                          clade_xor)
    _root = numba.int32(n_nodes) - numba.int32(1)
    full_xor = clade_xor[m, _root]
    _skip = numba.int32(right_child[m, _root])
    c1 = numba.int32(0)
    c2 = numba.int32(0)
    c3 = numba.int32(0)
    for v in range(numba.int32(n_nodes) - numba.int32(1)):
        if numba.int32(v) == _skip:
            continue
        cx = clade_xor[m, v]
        comp = numba.uint64(full_xor) ^ cx
        k = cx if cx < comp else comp
        c1 += ref_contains_device(k, rh1, numba.int32(n_ref))
        c2 += ref_contains_device(k, rh2, numba.int32(n_ref))
        c3 += ref_contains_device(k, rh3, numba.int32(n_ref))
    return c1, c2, c3


@cuda.jit(device=True, inline=True)
def snap_cbs_device(cbs_sq, scale):
    """Zero a squared branch score that is rounding rather than distance.

    ``scale`` is ``A + C``, the magnitude of the terms the difference is taken
    between.  Mirrors ``metric.branch_score.cv_from_scalars``.
    """
    if cbs_sq <= _BRANCH_SCORE_SNAP * scale:
        return numba.float64(0.0)
    return cbs_sq


@cuda.jit(device=True)
def normalized_s_sq_device(cbs_sq, shared, n_leaves, w, c_ref, r_ref):
    """Normalized squared distance ``(1-w) CBS^2 / c_ref + w RF / r_ref``.

    ``cbs_sq`` is the raw squared clade branch score; ``shared`` is the count of
    shared splits for this anchor.  A binary tree on ``n_leaves`` leaves has
    ``2 n_leaves - 3`` splits, so ``RF = 2 (2 n_leaves - 3) - 2 shared``.  Mirrors
    ``metric.branch_score._cbs_dist_quality``.  The result is clamped at zero.
    """
    cbs = cbs_sq if cbs_sq > numba.float64(0.0) else numba.float64(0.0)
    s_count = numba.float64(2) * numba.float64(n_leaves) - numba.float64(3)
    rf = numba.float64(2.0) * s_count - numba.float64(2.0) * numba.float64(shared)
    s_sq = (numba.float64(1.0) - w) * cbs / c_ref + w * rf / r_ref
    return s_sq if s_sq > numba.float64(0.0) else numba.float64(0.0)
