"""
GPU Felsenstein pruning via numba.cuda — stateless kernel functions.

Parallelism model
-----------------
One CUDA thread per site pattern.  The entire post-order traversal, root
reduction, and weighted log-likelihood sum are fused into a single kernel
launch.  Each thread processes all internal nodes sequentially for its
pattern column, then computes site_logL and contributes to the block-level
parallel sum, which is accumulated via a single atomic add per block.

Stateless path
--------------
``log_likelihood_gpu`` allocates device arrays per call; use it for one-off
calls and tests.  Hot-loop GPU sampling keeps all state GPU-resident across K
steps in the survey walk kernel (gpu_walk.py).

Ref: felsenstein1981pruning (peeling recursion).  The rescaling identity is
verified in docs/theory/algebra/felsenstein1981-per-node-rescaling.py.
Ref: ayres2019beagle3 (p. 1053: GPU parallelism over site patterns within each
node's partial likelihoods, with the tree traversed in sequence).  The concept
these kernels take from it is the site pattern as the unit of GPU parallelism.
The thread layout differs: here each thread holds one pattern and walks the
whole tree in one launch, where BEAGLE assigns threads over states and patterns
and launches once per node (beagle-lib ecf2ba5d, libhmsbeagle/GPU/
KernelLauncher.cpp, KernelLauncher::SetupKernelBlocksAndGrids).
Concept from: libpll-2 9be0d0a, src/maps.c, pll_map_nt (4-bit tip encoding;
see alignment.py).
Ref: quarimo (numba.cuda kernel patterns).
"""

from __future__ import annotations

import math

import numpy as np
import numba
from numba import cuda

from hifuku.alignment import Alignment
from hifuku.constants import _N_THREADS, _RESCALE_THRESHOLD, _SITE_L_FLOOR
from hifuku.substitution import EigenDecomp
from hifuku.tree_io import HifukuTree
from hifuku.pruning import _tip_partials_dna, _tip_partials_aa

_RESCALE_THRESHOLD_F32 = numba.float32(_RESCALE_THRESHOLD)
_SITE_L_FLOOR_F64 = numba.float64(_SITE_L_FLOOR)
# The device sites below floor site_L with an explicit conditional rather
# than max().  Two-argument max() and min() fail to resolve under
# @cuda.jit.  Workaround for https://github.com/numba/numba/issues/10753
# Sizes the shared-memory reduction of every kernel in this module.
_THREADS_PER_BLOCK = _N_THREADS


def _cuda_grid_1d(n: int, threads: int) -> int:
    return (n + threads - 1) // threads


def _build_node_order(tree: HifukuTree) -> np.ndarray:
    """Build int32 (n_internal, 3) array of [k, lc, rc] in post-order."""
    n_internal = tree.n_nodes - 1 - tree.n_leaves
    order = np.empty((n_internal, 3), dtype=np.int32)
    for idx, k in enumerate(tree.node_order):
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
    # Clamped as p_t() clamps: the reconstruction can round an entry whose exact
    # value is zero below it, and a negative probability becomes NaN at log().
    P_mat[:n_branches] = np.maximum(P_all, 0.0).astype(np.float32)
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

    Ref: felsenstein1981pruning. Ref: ayres2019beagle3 (p. 1053, site-pattern
    parallelism).
    """
    p = cuda.grid(1)
    tx = cuda.threadIdx.x
    shmem = cuda.shared.array(_THREADS_PER_BLOCK, numba.float64)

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

        floored = site_L if site_L > _SITE_L_FLOOR_F64 else _SITE_L_FLOOR_F64
        contrib = (math.log(floored) + log_scale[p]) * weights[p]
    else:
        contrib = numba.float64(0.0)

    # --- Parallel block reduction into shared memory ---
    shmem[tx] = contrib
    cuda.syncthreads()
    s = _THREADS_PER_BLOCK // 2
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

    Ref: felsenstein1981pruning. Ref: ayres2019beagle3 (p. 1053, site-pattern
    parallelism).
    """
    p = cuda.grid(1)
    tx = cuda.threadIdx.x
    shmem = cuda.shared.array(_THREADS_PER_BLOCK, numba.float64)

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

        floored = site_L if site_L > _SITE_L_FLOOR_F64 else _SITE_L_FLOOR_F64
        contrib = (math.log(floored) + log_scale[p]) * weights[p]
    else:
        contrib = numba.float64(0.0)

    shmem[tx] = contrib
    cuda.syncthreads()
    s = _THREADS_PER_BLOCK // 2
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
    shmem = cuda.shared.array(_THREADS_PER_BLOCK, numba.float64)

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
        floored = site_L if site_L > _SITE_L_FLOOR_F64 else _SITE_L_FLOOR_F64
        contrib = (math.log(floored) + log_scale[wi, p]) * weights[p]
    else:
        contrib = numba.float64(0.0)

    shmem[tx] = contrib
    cuda.syncthreads()
    s = _THREADS_PER_BLOCK // 2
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
    shmem = cuda.shared.array(_THREADS_PER_BLOCK, numba.float64)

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
        floored = site_L if site_L > _SITE_L_FLOOR_F64 else _SITE_L_FLOOR_F64
        contrib = (math.log(floored) + log_scale[wi, p]) * weights[p]
    else:
        contrib = numba.float64(0.0)

    shmem[tx] = contrib
    cuda.syncthreads()
    s = _THREADS_PER_BLOCK // 2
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

def _device_partials(tree: HifukuTree, tip_buf: np.ndarray, aln_map: dict,
                     n_states: int, n_patterns: int):
    """Allocate the partials of every node on the device, and copy the leaves.

    The kernel writes each internal node's partials before any parent reads
    them, so only the leaf rows, indices ``0`` to ``n_leaves - 1``, carry data
    in.  The host builds those rows as one new array, every page of which is
    written.  A host array of every node whose internal rows were never
    written took about 0.7 s to copy at 1024 taxa and 20 states on an NVIDIA
    GB10, against 4 ms for the leaf rows alone.
    """
    rows = [aln_map[tree.names[i]] for i in range(tree.n_leaves)]
    leaves = np.ascontiguousarray(tip_buf[rows], dtype=np.float32)
    d_partials = cuda.device_array((tree.n_nodes, n_states, n_patterns), dtype=np.float32)
    d_partials[:tree.n_leaves].copy_to_device(leaves)
    return d_partials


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

    tip_buf = _tip_partials_dna(alignment.patterns)

    P_mat_host  = _build_P_mat_batch(tree, model)
    node_order  = _build_node_order(tree)
    root        = tree.root
    lc, rc      = int(tree.left_child[root]), int(tree.right_child[root])

    d_partials   = _device_partials(tree, tip_buf, aln_map, 4, n_patterns)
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

    tip_buf = _tip_partials_aa(alignment.patterns)

    P_mat_host  = _build_P_mat_batch(tree, model)
    node_order  = _build_node_order(tree)
    root        = tree.root
    lc, rc      = int(tree.left_child[root]), int(tree.right_child[root])

    d_partials   = _device_partials(tree, tip_buf, aln_map, 20, n_patterns)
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
    Stateless: allocates device arrays per call.

    Ref: felsenstein1981pruning. Ref: ayres2019beagle3 (p. 1053, site-pattern
    parallelism). Ref: quarimo.
    """
    if alignment.seq_type == "DNA":
        return _log_likelihood_gpu_dna(tree, alignment, model)
    if alignment.seq_type == "AA":
        return _log_likelihood_gpu_aa(tree, alignment, model)
    raise NotImplementedError(
        f"GPU pruning not implemented for seq_type {alignment.seq_type!r}"
    )

