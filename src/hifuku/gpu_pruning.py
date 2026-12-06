"""
GPU Felsenstein pruning via numba.cuda — stateless kernel functions.

Parallelism model
-----------------
One CUDA thread per site pattern.  Each thread walks the non-root internal
nodes of the post-order in one kernel launch, for its pattern column, and
scales each node's partials by a power of two.  The host reads the partials
of the root's children and forms the site likelihoods and the weighted sum.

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
from hifuku.constants import _N_THREADS, _RESCALE_THRESHOLD
from hifuku.substitution import EigenDecomp
from hifuku.tree_io import HifukuTree
from hifuku.pruning import _tip_partials_dna, _tip_partials_aa

_RESCALE_THRESHOLD_F32 = numba.float32(_RESCALE_THRESHOLD)
_LN2_F64 = numba.float64(math.log(2.0))
# Threads per block of every kernel in this module.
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
# Traversal kernels (the host forms the root and the sum)

@cuda.jit
def _pruning_fused_dna(
    partials, P_mat, log_scale, node_order, n_internal, n_patterns, threshold
):
    """Post-order traversal only; root reduction done on host.

    A node whose largest partial passes ``threshold`` is scaled by the power
    of two of that element, which rounds nothing for normal results, and its
    exponent is added to an integer sum.  ``log_scale[p]`` receives the sum
    times ln 2 once.
    """
    p = cuda.grid(1)
    if p >= n_patterns:
        return
    exponent_sum = numba.int32(0)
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
            _mantissa, e = math.frexp(max_val)
            for s in range(4):
                partials[k, s, p] = math.ldexp(pk[s], -e)
            exponent_sum += e
        else:
            for s in range(4):
                partials[k, s, p] = pk[s]
    log_scale[p] += numba.float64(exponent_sum) * _LN2_F64


@cuda.jit
def _pruning_fused_aa(
    partials, P_mat, log_scale, node_order, n_internal, n_patterns, threshold
):
    """Post-order traversal only; root reduction done on host.  Scales as
    ``_pruning_fused_dna`` does."""
    p = cuda.grid(1)
    if p >= n_patterns:
        return
    exponent_sum = numba.int32(0)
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
            _mantissa, e = math.frexp(max_val)
            for s in range(20):
                partials[k, s, p] = math.ldexp(pk[s], -e)
            exponent_sum += e
        else:
            for s in range(20):
                partials[k, s, p] = pk[s]
    log_scale[p] += numba.float64(exponent_sum) * _LN2_F64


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

