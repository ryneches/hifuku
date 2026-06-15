"""
GPU Felsenstein pruning via numba.cuda.

Parallelism model
-----------------
One CUDA thread per site pattern.  The entire post-order traversal, root
reduction, and weighted log-likelihood sum are fused into a single kernel
launch.  Each thread processes all internal nodes sequentially for its
pattern column, then computes site_logL and contributes to the block-level
parallel sum, which is accumulated via a single atomic add per block.

Memory strategy
---------------
``GPULikelihoodEvaluator`` holds persistent device arrays across calls so
only the (small) P_mat needs to be uploaded each evaluation:

  Persistent (initialized once, alignment/topology-stable):
    d_partials  float32 (n_nodes, n_states, n_patterns)  tip rows fixed
    d_freqs     float64 (n_states,)
    d_weights   float64 (n_patterns,)

  Updated each call (~61 KB for 20-state, 39-node tree):
    d_P_mat     float32 (n_nodes, n_states, n_states)
    d_node_order int32  (n_internal, 3)  — rebuilt on topology change only

  Written and read each call (~4 KB):
    d_log_scale float64 (n_patterns,)  — zeroed before kernel
    d_logL_out  float64 (1,)           — zeroed, filled by atomic sum

Stateless path
--------------
``log_likelihood_gpu`` keeps a per-call-allocation path for backward
compatibility (tests, one-off calls).  Use ``GPULikelihoodEvaluator`` for
hot loops.

Ref: felsenstein1981pruning (peeling recursion).
Ref: ayres2019beagle3 (rescaling; 4-bit tip encoding).
Ref: quarimo (numba.cuda kernel patterns).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import numba
from numba import cuda

from hifuku.alignment import Alignment
from hifuku.substitution import EigenDecomp
from hifuku.tree_io import HifukuTree
from hifuku.pruning import _tip_partials_dna, _tip_partials_aa

_RESCALE_THRESHOLD_F32 = numba.float32(1e-20)
_THREADS_PER_BLOCK = 128  # must match the literal 128 in shared-memory kernels


def _cuda_grid_1d(n: int, threads: int) -> int:
    return (n + threads - 1) // threads


def _build_node_order(tree: HifukuTree) -> np.ndarray:
    """
    Build int32 (n_internal, 3) array of [k, lc, rc] in post-order.

    Quarimo D-006 pre-order assigns smaller indices to ancestors, so
    iterating from n_nodes-2 down to n_leaves gives post-order.
    """
    n_internal = tree.n_nodes - 1 - tree.n_leaves
    order = np.empty((n_internal, 3), dtype=np.int32)
    for idx, k in enumerate(range(tree.n_nodes - 2, tree.n_leaves - 1, -1)):
        order[idx, 0] = k
        order[idx, 1] = tree.left_child[k]
        order[idx, 2] = tree.right_child[k]
    return order


def _build_P_mat_batch(tree: HifukuTree, model: EigenDecomp) -> np.ndarray:
    """
    Build all per-branch P matrices in one vectorised NumPy call.

    Replaces tree.n_nodes-1 serial model.p_t(t) calls with three NumPy ops:
      exp_lt[b,j] = exp(eigvals[j] * t[b])
      M[b,i,k]   = sum_j U[i,j] * exp_lt[b,j] * U[k,j]   (einsum)
      P[b,i,k]   = inv_sqrt_pi[i] * M[b,i,k] * sqrt_pi[k]  (matches p_t())

    Returns float32 (n_nodes, n_states, n_states); root row left as zeros.
    """
    n_branches = tree.n_nodes - 1
    t_arr = tree.edge_len[:n_branches].astype(np.float64)

    exp_lt = np.exp(model.eigvals[np.newaxis, :] * t_arr[:, np.newaxis])
    M = np.einsum("ij,bj,kj->bik", model.U, exp_lt, model.U)
    # matches p_t(): inv_sqrt_pi[:, None] * M * sqrt_pi[None, :]
    P_all = (
        model.inv_sqrt_pi[np.newaxis, :, np.newaxis]
        * M
        * model.sqrt_pi[np.newaxis, np.newaxis, :]
    )
    P_mat = np.zeros((tree.n_nodes, model.n_states, model.n_states), dtype=np.float32)
    P_mat[:n_branches] = P_all.astype(np.float32)
    return P_mat


# ---------------------------------------------------------------------------
# Fused DNA kernel (traversal + root reduction + parallel sum)

@cuda.jit
def _pruning_fused_dna_root(
    partials,    # float32 (n_nodes, 4, n_patterns)
    P_mat,       # float32 (n_nodes, 4, 4)
    log_scale,   # float64 (n_patterns,)   zeroed before call
    node_order,  # int32  (n_internal, 3)
    n_internal,  # int32
    root_lc,     # int32
    root_rc,     # int32
    freqs,       # float64 (4,)
    weights,     # float64 (n_patterns,)
    logL_out,    # float64 (1,)   zeroed before call; atomic accumulator
    n_patterns,  # int32
    threshold,   # float32
):
    """
    Fused DNA (4-state) Felsenstein traversal, root reduction, and parallel
    block-level weighted log-likelihood sum.

    Each thread handles one pattern.  The sum is reduced within the block
    via shared memory (parallel reduction), then accumulated atomically.

    Ref: felsenstein1981pruning. Ref: ayres2019beagle3.
    """
    p = cuda.grid(1)
    tx = cuda.threadIdx.x
    shmem = cuda.shared.array(128, numba.float64)

    # --- Post-order traversal ---
    if p < n_patterns:
        for i in range(n_internal):
            k  = node_order[i, 0]
            lc = node_order[i, 1]
            rc = node_order[i, 2]
            pk = cuda.local.array(4, numba.float32)
            for s in range(4):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(4):
                    acc_l += P_mat[lc, s, x] * partials[lc, x, p]
                    acc_r += P_mat[rc, s, x] * partials[rc, x, p]
                pk[s] = acc_l * acc_r
            max_val = pk[0]
            for s in range(1, 4):
                if pk[s] > max_val:
                    max_val = pk[s]
            if max_val > threshold:
                inv = numba.float32(1.0) / max_val
                for s in range(4):
                    partials[k, s, p] = pk[s] * inv
                log_scale[p] += math.log(numba.float64(max_val))
            else:
                for s in range(4):
                    partials[k, s, p] = pk[s]

        # --- Root reduction ---
        site_L = numba.float64(0.0)
        for s in range(4):
            pl = numba.float32(0.0)
            pr = numba.float32(0.0)
            for x in range(4):
                pl += P_mat[root_lc, s, x] * partials[root_lc, x, p]
                pr += P_mat[root_rc, s, x] * partials[root_rc, x, p]
            site_L += freqs[s] * numba.float64(pl * pr)

        contrib = (math.log(site_L + numba.float64(1e-300)) + log_scale[p]) * weights[p]
    else:
        contrib = numba.float64(0.0)

    # --- Parallel block reduction into shared memory ---
    shmem[tx] = contrib
    cuda.syncthreads()
    s = 64
    while s >= 1:
        if tx < s:
            shmem[tx] += shmem[tx + s]
        cuda.syncthreads()
        s //= 2

    if tx == 0:
        cuda.atomic.add(logL_out, 0, shmem[0])


# ---------------------------------------------------------------------------
# Fused AA kernel (traversal + root reduction + parallel sum)

@cuda.jit
def _pruning_fused_aa_root(
    partials,    # float32 (n_nodes, 20, n_patterns)
    P_mat,       # float32 (n_nodes, 20, 20)
    log_scale,   # float64 (n_patterns,)
    node_order,  # int32  (n_internal, 3)
    n_internal,  # int32
    root_lc,     # int32
    root_rc,     # int32
    freqs,       # float64 (20,)
    weights,     # float64 (n_patterns,)
    logL_out,    # float64 (1,)
    n_patterns,  # int32
    threshold,   # float32
):
    """
    Fused AA (20-state) Felsenstein traversal, root reduction, and parallel sum.

    Ref: felsenstein1981pruning. Ref: ayres2019beagle3.
    """
    p = cuda.grid(1)
    tx = cuda.threadIdx.x
    shmem = cuda.shared.array(128, numba.float64)

    if p < n_patterns:
        for i in range(n_internal):
            k  = node_order[i, 0]
            lc = node_order[i, 1]
            rc = node_order[i, 2]
            pk = cuda.local.array(20, numba.float32)
            for s in range(20):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(20):
                    acc_l += P_mat[lc, s, x] * partials[lc, x, p]
                    acc_r += P_mat[rc, s, x] * partials[rc, x, p]
                pk[s] = acc_l * acc_r
            max_val = pk[0]
            for s in range(1, 20):
                if pk[s] > max_val:
                    max_val = pk[s]
            if max_val > threshold:
                inv = numba.float32(1.0) / max_val
                for s in range(20):
                    partials[k, s, p] = pk[s] * inv
                log_scale[p] += math.log(numba.float64(max_val))
            else:
                for s in range(20):
                    partials[k, s, p] = pk[s]

        # --- Root reduction ---
        site_L = numba.float64(0.0)
        for s in range(20):
            pl = numba.float32(0.0)
            pr = numba.float32(0.0)
            for x in range(20):
                pl += P_mat[root_lc, s, x] * partials[root_lc, x, p]
                pr += P_mat[root_rc, s, x] * partials[root_rc, x, p]
            site_L += freqs[s] * numba.float64(pl * pr)

        contrib = (math.log(site_L + numba.float64(1e-300)) + log_scale[p]) * weights[p]
    else:
        contrib = numba.float64(0.0)

    shmem[tx] = contrib
    cuda.syncthreads()
    s = 64
    while s >= 1:
        if tx < s:
            shmem[tx] += shmem[tx + s]
        cuda.syncthreads()
        s //= 2

    if tx == 0:
        cuda.atomic.add(logL_out, 0, shmem[0])


# ---------------------------------------------------------------------------
# Batched kernels — one launch evaluates n_walkers trees simultaneously
#
# Grid layout: n_walkers * n_blocks_pw blocks.
#   wi = blockIdx.x // n_blocks_pw   (walker index)
#   bi = blockIdx.x %  n_blocks_pw   (block within walker)
#   p  = bi * blockDim.x + threadIdx.x  (pattern index)
#
# All walkers are independent; each block contributes one block-level sum
# to logL_out[wi] via atomic add.  n_walkers * n_blocks_pw blocks keep the
# GPU occupied far better than n_walkers separate small-grid kernel calls.

@cuda.jit
def _pruning_batched_dna_root(
    partials,    # float32 (n_walkers, n_nodes, 4, n_patterns)
    P_mat,       # float32 (n_walkers, n_nodes, 4, 4)
    log_scale,   # float64 (n_walkers, n_patterns)
    node_order,  # int32   (n_walkers, n_internal, 3)
    n_internal,  # int32
    lc_arr,      # int32   (n_walkers,)
    rc_arr,      # int32   (n_walkers,)
    freqs,       # float64 (4,)
    weights,     # float64 (n_patterns,)
    logL_out,    # float64 (n_walkers,)
    n_patterns,  # int32
    n_walkers,   # int32
    n_blocks_pw, # int32
    threshold,   # float32
):
    tx = cuda.threadIdx.x
    bx = cuda.blockIdx.x
    wi = bx // n_blocks_pw
    bi = bx %  n_blocks_pw
    p  = bi * cuda.blockDim.x + tx
    shmem = cuda.shared.array(128, numba.float64)

    if wi < n_walkers and p < n_patterns:
        for i in range(n_internal):
            k  = node_order[wi, i, 0]
            lc = node_order[wi, i, 1]
            rc = node_order[wi, i, 2]
            pk = cuda.local.array(4, numba.float32)
            for s in range(4):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(4):
                    acc_l += P_mat[wi, lc, s, x] * partials[wi, lc, x, p]
                    acc_r += P_mat[wi, rc, s, x] * partials[wi, rc, x, p]
                pk[s] = acc_l * acc_r
            max_val = pk[0]
            for s in range(1, 4):
                if pk[s] > max_val:
                    max_val = pk[s]
            if max_val > threshold:
                inv = numba.float32(1.0) / max_val
                for s in range(4):
                    partials[wi, k, s, p] = pk[s] * inv
                log_scale[wi, p] += math.log(numba.float64(max_val))
            else:
                for s in range(4):
                    partials[wi, k, s, p] = pk[s]

        lc = lc_arr[wi]
        rc = rc_arr[wi]
        site_L = numba.float64(0.0)
        for s in range(4):
            pl = numba.float32(0.0)
            pr = numba.float32(0.0)
            for x in range(4):
                pl += P_mat[wi, lc, s, x] * partials[wi, lc, x, p]
                pr += P_mat[wi, rc, s, x] * partials[wi, rc, x, p]
            site_L += freqs[s] * numba.float64(pl * pr)
        contrib = (math.log(site_L + numba.float64(1e-300)) + log_scale[wi, p]) * weights[p]
    else:
        contrib = numba.float64(0.0)

    shmem[tx] = contrib
    cuda.syncthreads()
    s = 64
    while s >= 1:
        if tx < s:
            shmem[tx] += shmem[tx + s]
        cuda.syncthreads()
        s //= 2
    if tx == 0 and wi < n_walkers:
        cuda.atomic.add(logL_out, wi, shmem[0])


@cuda.jit
def _pruning_batched_aa_root(
    partials,    # float32 (n_walkers, n_nodes, 20, n_patterns)
    P_mat,       # float32 (n_walkers, n_nodes, 20, 20)
    log_scale,   # float64 (n_walkers, n_patterns)
    node_order,  # int32   (n_walkers, n_internal, 3)
    n_internal,  # int32
    lc_arr,      # int32   (n_walkers,)
    rc_arr,      # int32   (n_walkers,)
    freqs,       # float64 (20,)
    weights,     # float64 (n_patterns,)
    logL_out,    # float64 (n_walkers,)
    n_patterns,  # int32
    n_walkers,   # int32
    n_blocks_pw, # int32
    threshold,   # float32
):
    tx = cuda.threadIdx.x
    bx = cuda.blockIdx.x
    wi = bx // n_blocks_pw
    bi = bx %  n_blocks_pw
    p  = bi * cuda.blockDim.x + tx
    shmem = cuda.shared.array(128, numba.float64)

    if wi < n_walkers and p < n_patterns:
        for i in range(n_internal):
            k  = node_order[wi, i, 0]
            lc = node_order[wi, i, 1]
            rc = node_order[wi, i, 2]
            pk = cuda.local.array(20, numba.float32)
            for s in range(20):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(20):
                    acc_l += P_mat[wi, lc, s, x] * partials[wi, lc, x, p]
                    acc_r += P_mat[wi, rc, s, x] * partials[wi, rc, x, p]
                pk[s] = acc_l * acc_r
            max_val = pk[0]
            for s in range(1, 20):
                if pk[s] > max_val:
                    max_val = pk[s]
            if max_val > threshold:
                inv = numba.float32(1.0) / max_val
                for s in range(20):
                    partials[wi, k, s, p] = pk[s] * inv
                log_scale[wi, p] += math.log(numba.float64(max_val))
            else:
                for s in range(20):
                    partials[wi, k, s, p] = pk[s]

        lc = lc_arr[wi]
        rc = rc_arr[wi]
        site_L = numba.float64(0.0)
        for s in range(20):
            pl = numba.float32(0.0)
            pr = numba.float32(0.0)
            for x in range(20):
                pl += P_mat[wi, lc, s, x] * partials[wi, lc, x, p]
                pr += P_mat[wi, rc, s, x] * partials[wi, rc, x, p]
            site_L += freqs[s] * numba.float64(pl * pr)
        contrib = (math.log(site_L + numba.float64(1e-300)) + log_scale[wi, p]) * weights[p]
    else:
        contrib = numba.float64(0.0)

    shmem[tx] = contrib
    cuda.syncthreads()
    s = 64
    while s >= 1:
        if tx < s:
            shmem[tx] += shmem[tx + s]
        cuda.syncthreads()
        s //= 2
    if tx == 0 and wi < n_walkers:
        cuda.atomic.add(logL_out, wi, shmem[0])


# ---------------------------------------------------------------------------
# Stateless fused kernels (no root reduction; D->H path for tests)

@cuda.jit
def _pruning_fused_dna(
    partials, P_mat, log_scale, node_order, n_internal, n_patterns, threshold
):
    """Post-order traversal only; root reduction done on host."""
    p = cuda.grid(1)
    if p >= n_patterns:
        return
    for i in range(n_internal):
        k  = node_order[i, 0]
        lc = node_order[i, 1]
        rc = node_order[i, 2]
        pk = cuda.local.array(4, numba.float32)
        for s in range(4):
            acc_l = numba.float32(0.0)
            acc_r = numba.float32(0.0)
            for x in range(4):
                acc_l += P_mat[lc, s, x] * partials[lc, x, p]
                acc_r += P_mat[rc, s, x] * partials[rc, x, p]
            pk[s] = acc_l * acc_r
        max_val = pk[0]
        for s in range(1, 4):
            if pk[s] > max_val:
                max_val = pk[s]
        if max_val > threshold:
            inv = numba.float32(1.0) / max_val
            for s in range(4):
                partials[k, s, p] = pk[s] * inv
            log_scale[p] += math.log(numba.float64(max_val))
        else:
            for s in range(4):
                partials[k, s, p] = pk[s]


@cuda.jit
def _pruning_fused_aa(
    partials, P_mat, log_scale, node_order, n_internal, n_patterns, threshold
):
    """Post-order traversal only; root reduction done on host."""
    p = cuda.grid(1)
    if p >= n_patterns:
        return
    for i in range(n_internal):
        k  = node_order[i, 0]
        lc = node_order[i, 1]
        rc = node_order[i, 2]
        pk = cuda.local.array(20, numba.float32)
        for s in range(20):
            acc_l = numba.float32(0.0)
            acc_r = numba.float32(0.0)
            for x in range(20):
                acc_l += P_mat[lc, s, x] * partials[lc, x, p]
                acc_r += P_mat[rc, s, x] * partials[rc, x, p]
            pk[s] = acc_l * acc_r
        max_val = pk[0]
        for s in range(1, 20):
            if pk[s] > max_val:
                max_val = pk[s]
        if max_val > threshold:
            inv = numba.float32(1.0) / max_val
            for s in range(20):
                partials[k, s, p] = pk[s] * inv
            log_scale[p] += math.log(numba.float64(max_val))
        else:
            for s in range(20):
                partials[k, s, p] = pk[s]


# ---------------------------------------------------------------------------
# Stateless entry points (used by log_likelihood_gpu and tests)

def _log_likelihood_gpu_dna(
    tree: HifukuTree,
    alignment: Alignment,
    model: EigenDecomp,
) -> float:
    if model.n_states != 4:
        raise ValueError(f"Expected 4-state model, got {model.n_states}")

    n_patterns = alignment.patterns.shape[1]
    aln_map: dict[str, int] = {lbl: j for j, lbl in enumerate(alignment.index.labels)}
    for i in range(tree.n_leaves):
        if tree.names[i] not in aln_map:
            raise ValueError(f"Tree leaf '{tree.names[i]}' not found in alignment")

    partials_host = np.zeros((tree.n_nodes, 4, n_patterns), dtype=np.float32)
    tip_buf = _tip_partials_dna(alignment.patterns)
    for i in range(tree.n_leaves):
        partials_host[i] = tip_buf[aln_map[tree.names[i]]]

    P_mat_host  = _build_P_mat_batch(tree, model)
    node_order  = _build_node_order(tree)
    root        = tree.root
    lc, rc      = int(tree.left_child[root]), int(tree.right_child[root])

    d_partials   = cuda.to_device(partials_host)
    d_P_mat      = cuda.to_device(P_mat_host)
    d_log_scale  = cuda.to_device(np.zeros(n_patterns, dtype=np.float64))
    d_node_order = cuda.to_device(node_order)

    threads = _THREADS_PER_BLOCK
    blocks  = max(1, _cuda_grid_1d(n_patterns, threads))
    _pruning_fused_dna[blocks, threads](
        d_partials, d_P_mat, d_log_scale,
        d_node_order, np.int32(len(node_order)), np.int32(n_patterns),
        _RESCALE_THRESHOLD_F32,
    )

    root_lc_p = d_partials[lc].copy_to_host()
    root_rc_p = d_partials[rc].copy_to_host()
    log_scale = d_log_scale.copy_to_host()

    root_partial = (P_mat_host[lc] @ root_lc_p) * (P_mat_host[rc] @ root_rc_p)
    freqs_f32 = model.freqs.astype(np.float32)
    site_L    = freqs_f32 @ root_partial
    site_logL = np.log(site_L.astype(np.float64)) + log_scale
    return float(np.dot(alignment.weights.astype(np.float64), site_logL))


def _log_likelihood_gpu_aa(
    tree: HifukuTree,
    alignment: Alignment,
    model: EigenDecomp,
) -> float:
    if model.n_states != 20:
        raise ValueError(f"Expected 20-state model for AA, got {model.n_states}")

    n_patterns = alignment.patterns.shape[1]
    aln_map: dict[str, int] = {lbl: j for j, lbl in enumerate(alignment.index.labels)}
    for i in range(tree.n_leaves):
        if tree.names[i] not in aln_map:
            raise ValueError(f"Tree leaf '{tree.names[i]}' not found in alignment")

    partials_host = np.zeros((tree.n_nodes, 20, n_patterns), dtype=np.float32)
    tip_buf = _tip_partials_aa(alignment.patterns)
    for i in range(tree.n_leaves):
        partials_host[i] = tip_buf[aln_map[tree.names[i]]]

    P_mat_host  = _build_P_mat_batch(tree, model)
    node_order  = _build_node_order(tree)
    root        = tree.root
    lc, rc      = int(tree.left_child[root]), int(tree.right_child[root])

    d_partials   = cuda.to_device(partials_host)
    d_P_mat      = cuda.to_device(P_mat_host)
    d_log_scale  = cuda.to_device(np.zeros(n_patterns, dtype=np.float64))
    d_node_order = cuda.to_device(node_order)

    threads = _THREADS_PER_BLOCK
    blocks  = max(1, _cuda_grid_1d(n_patterns, threads))
    _pruning_fused_aa[blocks, threads](
        d_partials, d_P_mat, d_log_scale,
        d_node_order, np.int32(len(node_order)), np.int32(n_patterns),
        _RESCALE_THRESHOLD_F32,
    )

    root_lc_p = d_partials[lc].copy_to_host()
    root_rc_p = d_partials[rc].copy_to_host()
    log_scale = d_log_scale.copy_to_host()

    root_partial = (P_mat_host[lc] @ root_lc_p) * (P_mat_host[rc] @ root_rc_p)
    freqs_f32 = model.freqs.astype(np.float32)
    site_L    = freqs_f32 @ root_partial
    site_logL = np.log(site_L.astype(np.float64)) + log_scale
    return float(np.dot(alignment.weights.astype(np.float64), site_logL))


def log_likelihood_gpu(
    tree: HifukuTree,
    alignment: Alignment,
    model: EigenDecomp,
) -> float:
    """
    Compute total log-likelihood via GPU Felsenstein pruning.

    Dispatches to a 4-state kernel for DNA or a 20-state kernel for AA.
    Stateless: allocates device arrays per call.  Use GPULikelihoodEvaluator
    for hot loops.

    Ref: felsenstein1981pruning. Ref: ayres2019beagle3. Ref: quarimo.
    """
    if alignment.seq_type == "DNA":
        return _log_likelihood_gpu_dna(tree, alignment, model)
    if alignment.seq_type == "AA":
        return _log_likelihood_gpu_aa(tree, alignment, model)
    raise NotImplementedError(
        f"GPU pruning not implemented for seq_type {alignment.seq_type!r}"
    )


# ---------------------------------------------------------------------------
# Persistent evaluator — avoids per-call device allocation and tip upload

class GPULikelihoodEvaluator:
    """
    Persistent GPU state for one (alignment, model) walker.

    Tip partials and the stationary frequency / site-weight vectors are
    uploaded once at construction.  Each call uploads only the P_mat
    (~61 KB for a 20-state, 39-node tree) and re-uses all other device
    arrays, reducing H→D traffic by ~97% relative to the stateless path.

    The fused ``_pruning_fused_{dna,aa}_root`` kernel performs the
    post-order traversal, root reduction, and parallel block sum in one
    launch; only a single float64 is copied back from the device.

    Parameters
    ----------
    alignment : fixed alignment for this walker
    model     : fixed substitution model
    tree      : initial tree (determines leaf→taxon mapping; must match
                all subsequent trees passed to __call__)
    """

    def __init__(
        self,
        alignment: Alignment,
        model: EigenDecomp,
        tree: HifukuTree,
    ) -> None:
        n_states   = model.n_states
        n_patterns = alignment.patterns.shape[1]
        n_nodes    = tree.n_nodes

        if alignment.seq_type not in ("DNA", "AA"):
            raise NotImplementedError(f"seq_type {alignment.seq_type!r}")

        tip_buf = (
            _tip_partials_dna(alignment.patterns)
            if alignment.seq_type == "DNA"
            else _tip_partials_aa(alignment.patterns)
        )
        aln_map: dict[str, int] = {
            lbl: j for j, lbl in enumerate(alignment.index.labels)
        }

        partials_init = np.zeros((n_nodes, n_states, n_patterns), dtype=np.float32)
        for i in range(tree.n_leaves):
            partials_init[i] = tip_buf[aln_map[tree.names[i]]]

        # Persistent device arrays
        self._d_partials  = cuda.to_device(partials_init)
        self._d_P_mat     = cuda.device_array((n_nodes, n_states, n_states), dtype=np.float32)
        self._d_log_scale = cuda.device_array(n_patterns, dtype=np.float64)
        self._d_logL_out  = cuda.device_array(1, dtype=np.float64)
        self._d_freqs     = cuda.to_device(model.freqs.astype(np.float64))
        self._d_weights   = cuda.to_device(alignment.weights.astype(np.float64))

        self._zeros_log_scale = np.zeros(n_patterns, dtype=np.float64)
        self._zeros_logL      = np.zeros(1, dtype=np.float64)

        self._n_patterns = np.int32(n_patterns)
        self._seq_type   = alignment.seq_type
        self._n_leaves   = tree.n_leaves
        self._n_states   = n_states
        self._aln_map    = aln_map
        self._tip_buf    = tip_buf
        self._leaf_names: list[str] = list(tree.names[:tree.n_leaves])

        # Cache node_order; rebuilt only on topology change
        self._node_order = _build_node_order(tree)
        self._d_node_order = cuda.to_device(self._node_order)
        self._n_internal = np.int32(len(self._node_order))

        self._threads = _THREADS_PER_BLOCK
        self._blocks  = max(1, _cuda_grid_1d(int(n_patterns), _THREADS_PER_BLOCK))

        # Per-evaluator stream so concurrent callers (multi-walker) can overlap
        self._stream = cuda.stream()

    def _update_topology(self, tree: HifukuTree) -> None:
        """Rebuild and re-upload node_order; refresh tip rows if leaf order changed."""
        names = list(tree.names[:self._n_leaves])
        if names != self._leaf_names:
            # Leaf→taxon mapping changed (e.g. after Newick round-trip); refresh tips.
            self._leaf_names = names
            n_patterns = int(self._n_patterns)
            partials_new = np.zeros(
                (tree.n_nodes, self._n_states, n_patterns), dtype=np.float32
            )
            for i in range(self._n_leaves):
                partials_new[i] = self._tip_buf[self._aln_map[names[i]]]
            self._d_partials.copy_to_device(partials_new)
        self._node_order  = _build_node_order(tree)
        self._d_node_order = cuda.to_device(self._node_order)
        self._n_internal  = np.int32(len(self._node_order))

    def __call__(self, tree: HifukuTree, model: EigenDecomp) -> float:
        """
        Evaluate log-likelihood for *tree* using the persistent GPU state.

        Only P_mat (~61 KB) is uploaded per call.  Returns a Python float.
        """
        # Rebuild topology if it changed (NNI/SPR)
        if list(tree.names[:self._n_leaves]) != self._leaf_names:
            self._update_topology(tree)

        # Batched P_mat → upload into persistent device buffer (async)
        P_mat_host = _build_P_mat_batch(tree, model)
        self._d_P_mat.copy_to_device(P_mat_host, stream=self._stream)

        # Reset scratch arrays (async in same stream)
        self._d_log_scale.copy_to_device(self._zeros_log_scale, stream=self._stream)
        self._d_logL_out.copy_to_device(self._zeros_logL, stream=self._stream)

        root   = tree.root
        lc     = np.int32(tree.left_child[root])
        rc     = np.int32(tree.right_child[root])
        kernel = (
            _pruning_fused_dna_root
            if self._seq_type == "DNA"
            else _pruning_fused_aa_root
        )
        kernel[self._blocks, self._threads, self._stream](
            self._d_partials, self._d_P_mat, self._d_log_scale,
            self._d_node_order, self._n_internal,
            lc, rc,
            self._d_freqs, self._d_weights,
            self._d_logL_out, self._n_patterns, _RESCALE_THRESHOLD_F32,
        )

        self._stream.synchronize()
        return float(self._d_logL_out.copy_to_host()[0])


# ---------------------------------------------------------------------------
# Batched evaluator — single kernel for all walkers per round

class BatchedGPUEvaluator:
    """
    Evaluate logL for n_walkers trees in one kernel launch.

    Layout: all walker data is stacked into 4-D device arrays
    (n_walkers, n_nodes, n_states, n_patterns).  One kernel call with
    n_walkers * n_blocks_per_walker blocks evaluates every walker
    simultaneously, giving the GPU enough work to fill its SMs.

    Usage in run_field (hot loop)::

        logL_arr = batch_eval(proposed_trees, model)   # shape (n_walkers,)

    Parameters
    ----------
    alignment     : alignment shared by all walkers
    model         : substitution model shared by all walkers
    template_tree : any tree with the correct taxon set (used to set up
                    node index layout; topology is updated each call)
    n_walkers     : number of walkers to batch
    """

    def __init__(
        self,
        alignment: Alignment,
        model: EigenDecomp,
        template_tree: HifukuTree,
        n_walkers: int,
    ) -> None:
        n_states   = model.n_states
        n_patterns = alignment.patterns.shape[1]
        n_nodes    = template_tree.n_nodes
        n_leaves   = template_tree.n_leaves
        n_internal = n_nodes - 1 - n_leaves  # non-root internal nodes

        if alignment.seq_type not in ("DNA", "AA"):
            raise NotImplementedError(f"seq_type {alignment.seq_type!r}")

        tip_buf = (
            _tip_partials_dna(alignment.patterns)
            if alignment.seq_type == "DNA"
            else _tip_partials_aa(alignment.patterns)
        )
        aln_map: dict[str, int] = {
            lbl: j for j, lbl in enumerate(alignment.index.labels)
        }

        # Stacked partials: tip rows same for all walkers, internal rows
        # written in-kernel and never uploaded after initialization.
        partials_init = np.zeros(
            (n_walkers, n_nodes, n_states, n_patterns), dtype=np.float32
        )
        for wi in range(n_walkers):
            for i in range(n_leaves):
                partials_init[wi, i] = tip_buf[aln_map[template_tree.names[i]]]

        self._d_partials  = cuda.to_device(partials_init)
        self._d_P_mat     = cuda.device_array(
            (n_walkers, n_nodes, n_states, n_states), dtype=np.float32
        )
        self._d_log_scale = cuda.device_array((n_walkers, n_patterns), dtype=np.float64)
        self._d_logL_out  = cuda.device_array(n_walkers, dtype=np.float64)
        self._d_freqs     = cuda.to_device(model.freqs.astype(np.float64))
        self._d_weights   = cuda.to_device(alignment.weights.astype(np.float64))

        no_stack = np.stack(
            [_build_node_order(template_tree)] * n_walkers
        ).astype(np.int32)
        self._d_node_order = cuda.to_device(no_stack)
        self._d_lc = cuda.device_array(n_walkers, dtype=np.int32)
        self._d_rc = cuda.device_array(n_walkers, dtype=np.int32)

        self._zeros_log_scale = np.zeros((n_walkers, n_patterns), dtype=np.float64)
        self._zeros_logL      = np.zeros(n_walkers, dtype=np.float64)

        self._n_walkers  = n_walkers
        self._n_patterns = np.int32(n_patterns)
        self._n_internal = np.int32(n_internal)
        self._n_leaves   = n_leaves
        self._n_states   = n_states
        self._seq_type   = alignment.seq_type
        self._aln_map    = aln_map
        self._tip_buf    = tip_buf

        self._threads        = _THREADS_PER_BLOCK
        self._n_blocks_pw    = np.int32(max(1, _cuda_grid_1d(n_patterns, _THREADS_PER_BLOCK)))
        self._total_blocks   = int(n_walkers) * int(self._n_blocks_pw)

        # Track per-walker leaf ordering to detect topology changes
        self._leaf_names: list[list[str]] = [
            list(template_tree.names[:n_leaves]) for _ in range(n_walkers)
        ]

    def __call__(
        self,
        trees: list,
        model: EigenDecomp,
    ) -> np.ndarray:
        """
        Evaluate logL for all trees in one kernel launch.

        Returns float64 numpy array of shape (n_walkers,).
        """
        # Build stacked P_mats (n_walkers, n_nodes, n_states, n_states)
        P_mat_stack = np.stack([_build_P_mat_batch(t, model) for t in trees])
        self._d_P_mat.copy_to_device(P_mat_stack)

        # Build stacked node_orders and root children
        node_order_stack = np.stack([_build_node_order(t) for t in trees]).astype(np.int32)
        self._d_node_order.copy_to_device(node_order_stack)

        lc_host = np.array([int(t.left_child[t.root])  for t in trees], dtype=np.int32)
        rc_host = np.array([int(t.right_child[t.root]) for t in trees], dtype=np.int32)
        self._d_lc.copy_to_device(lc_host)
        self._d_rc.copy_to_device(rc_host)

        # Refresh tip rows for any walker whose leaf order changed
        for wi, tree in enumerate(trees):
            names = list(tree.names[:self._n_leaves])
            if names != self._leaf_names[wi]:
                self._leaf_names[wi] = names
                new_tips = np.zeros(
                    (self._n_leaves, self._n_states, int(self._n_patterns)),
                    dtype=np.float32,
                )
                for i, nm in enumerate(names):
                    new_tips[i] = self._tip_buf[self._aln_map[nm]]
                # Overwrite only the tip slice for this walker
                self._d_partials[wi, :self._n_leaves].copy_to_device(new_tips)

        # Reset scratch arrays
        self._d_log_scale.copy_to_device(self._zeros_log_scale)
        self._d_logL_out.copy_to_device(self._zeros_logL)

        kernel = (
            _pruning_batched_dna_root
            if self._seq_type == "DNA"
            else _pruning_batched_aa_root
        )
        kernel[self._total_blocks, self._threads](
            self._d_partials, self._d_P_mat, self._d_log_scale,
            self._d_node_order, self._n_internal,
            self._d_lc, self._d_rc,
            self._d_freqs, self._d_weights,
            self._d_logL_out, self._n_patterns,
            np.int32(self._n_walkers), self._n_blocks_pw,
            _RESCALE_THRESHOLD_F32,
        )

        cuda.synchronize()
        return self._d_logL_out.copy_to_host()
