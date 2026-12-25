"""The squared quartet distance of every pair of a set of trees, on a WebGPU device.

The minimum spanning tree of a survey's elites needs the distance of every
pair of elites.  Under the quartet metric, each pair costs N divergences, so
this module adds the divergences on the device.  The host reads the quartet
columns of each tree on the sample once (:func:`pair_columns`).  The pair
dispatch (``quartet.wgsl``, section ``pairs``) then gives the shape term
d_shape^2 of each pair in float32.  The host adds the rate term in float64:

    d^2 = (1 - rho) d_shape^2 + rho H^2.

The columns of a large set of trees do not fit one storage binding.  So the
trees go in blocks of :func:`block_size` trees, and the kernel binds two
blocks at a time.  It takes the pairs within one block and the pairs across
two blocks, at most :data:`~hifuku.constants.QUARTET_PAIR_SUBMIT` pairs in one
submit.

The device forms each scaled length as ``(k / s) c`` from the float32 central
length c and the float32 mean total length s, in the order of the WGSL walk.
Each of c and s is a float64 host value rounded once to float32.  The float32
bound of :func:`hifuku.precision.quartet_squared_distance_error` covers these
values at the depth ``quartet_reduction_depth(N, QUARTET_PAIR_THREADS)``.
The conditions are ``path_edges >= 2`` and ``path_edges + N + 1 <= 2^28``.
The derivation is in
docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py,
section 1d.  A device value and the square of the float64 numba value
(:meth:`hifuku.metric.QuartetMetric.pair_distance_function`) agree within
:func:`pair_squared_bounds`.  That bound is the float64 bound, plus gamma_3
of float64 times d^2 for squaring the numba distance, plus the float32 bound
evaluated at d^2 plus those two terms.
"""
from __future__ import annotations

import math
import time

import numpy as np

from hifuku.constants import (QUARTET_PAIR_SIZE_LIMIT, QUARTET_PAIR_SUBMIT,
                              QUARTET_PAIR_THREADS)
from hifuku.wgsl.library import sections

#: The 32-bit words of the columns of one tree for each quartet: the
#: topology and c_q.
_COLUMN_WORDS = 2


class PairsStopped(Exception):
    """The ``stop`` function of :func:`pair_squared_distances` returned True.

    The function gives no partial result.
    """


def pair_columns(metric, trees, sample) -> tuple:
    """Return the quartet columns of each tree on ``sample``, as the device reads them.

    Each row is that of one tree: the topology and the central length of each
    quartet, from :func:`hifuku.metric.quartet.quartet_columns`, and s, the
    tree's mean total quartet length, as :class:`~hifuku.metric.QuartetMetric`
    computes it.

    Parameters
    ----------
    metric : QuartetMetric
        The metric.
    trees : sequence of HifukuTree
        The trees, with ``global_leaf_indices`` set.  Each tree must hold
        every taxon of the sample.
    sample : QuartetSample
        The sample, with at least one quartet.

    Returns
    -------
    top : np.ndarray
        int32, shape (n, N).  -1 where the central length is zero.
    central : np.ndarray
        float32, shape (n, N).  The float64 central lengths, rounded once.
    s : np.ndarray
        float64, shape (n,).

    Raises
    ------
    ValueError
        If a tree does not hold a taxon of the sample.
    """
    from hifuku.metric.quartet import _mean_total_length, quartet_columns
    trees = list(trees)
    quartets = sample.quartets
    n, N = len(trees), quartets.shape[0]
    top = np.empty((n, N), dtype=np.int32)
    central = np.empty((n, N), dtype=np.float32)
    s = np.empty(n, dtype=np.float64)
    for row, tree in enumerate(trees):
        t, c, p = quartet_columns(tree, quartets)
        top[row] = t
        central[row] = c
        s[row] = _mean_total_length(c, p)
    return top, central, s


def pair_squared_bounds(metric, trees, squared) -> np.ndarray:
    """Return a bound on the difference between the device and the numba ``d^2``.

    For each pair (i, j), i < j, in the condensed order of
    :func:`pair_squared_distances`, the bound holds for
    ``|device - numba^2|``.  It is the sum of two terms.  The first is the
    float32 bound of :func:`hifuku.precision.quartet_squared_distance_error`
    at ``threads=QUARTET_PAIR_THREADS``, the depth of the device reduction.
    The second is the float64 bound of the same function, plus gamma_3 of
    float64 times ``d^2``, for the rounding of the square root and of the
    product that give ``numba^2`` from the numba distance.

    Parameters
    ----------
    metric : QuartetMetric
        The metric, with the sample on which the distances are measured.
    trees : sequence of HifukuTree
        The trees.
    squared : np.ndarray
        float64, shape (n (n - 1) / 2,).  The squares of the numba
        distances, in the condensed order.

    Returns
    -------
    np.ndarray
        float64, the same shape as ``squared``.
    """
    from hifuku.constants import UNIT_ROUNDOFF
    from hifuku.precision import quartet_squared_distance_error
    from hifuku.precision.bounds import _gamma
    trees = list(trees)
    squared = np.asarray(squared, dtype=np.float64)
    n = len(metric.sample)
    i, j = np.triu_indices(len(trees), 1)
    nodes = np.array([t.n_nodes for t in trees], dtype=np.int64)
    edges = np.maximum(nodes[i], nodes[j]) - 1
    gamma = _gamma(3, UNIT_ROUNDOFF["float64"])
    bound = np.empty(len(squared), dtype=np.float64)
    for p, (d2, e) in enumerate(zip(squared, edges)):
        host = quartet_squared_distance_error(n, "float64", d2, int(e), metric.rho)
        host += gamma * d2
        bound[p] = host + quartet_squared_distance_error(
            n, "float32", d2 + host, int(e), metric.rho, threads=QUARTET_PAIR_THREADS)
    return bound


def _device(device):
    from hifuku.wgsl.device import default_device
    return default_device() if device is None else device


def _binding_limit(device) -> int:
    """The largest buffer, in bytes, that one binding of ``device`` can hold."""
    from hifuku.wgsl.device import buffer_limit, storage_limit
    return min(storage_limit(device), buffer_limit(device))


def block_size(n_quartets: int, device=None) -> int:
    """Return the most trees whose columns fit one storage binding of the device.

    The columns of one tree take ``8 n_quartets`` bytes.

    Raises
    ------
    ValueError
        If the columns of one tree do not fit one binding.
    """
    limit = _binding_limit(_device(device))
    per_tree = 4 * _COLUMN_WORDS * int(n_quartets)
    if per_tree > limit:
        raise ValueError(f"the quartet columns of one tree take {per_tree} bytes, "
                         f"more than the {limit} bytes of one storage binding of "
                         f"this device.")
    return limit // per_tree


def pairs_source(metric, n_quartets: int) -> str:
    """Return the WGSL source of the pair dispatch for a sample of ``n_quartets``.

    The kernel binds the columns of block A and of block B, the s of each
    block, the pair list and the output, in this order.
    """
    from hifuku.wgsl.placement import divergence_constants
    parts = sections("quartet")
    header = (f"const N_QUARTETS: u32 = {int(n_quartets)}u;\n"
              f"const WORKGROUP: u32 = {QUARTET_PAIR_THREADS}u;\n"
              + divergence_constants(float(np.float32(metric.k))))
    return header + parts["divergence"] + parts["pairs"]


def _block_words(top, central, first, last) -> np.ndarray:
    """The column buffer of trees ``first`` to ``last - 1``: two planes per tree."""
    words = np.empty((last - first, _COLUMN_WORDS, top.shape[1]), dtype=np.uint32)
    words[:, 0] = top[first:last].view(np.uint32)
    words[:, 1] = central[first:last].view(np.uint32)
    return words.ravel()


def _block_pairs(start_a, end_a, start_b, end_b):
    """The pairs (i, j), i < j, of trees i in block A and j in block B, in
    row-major order, as local indices of the blocks and as global ones."""
    if start_a == start_b:
        i, j = np.triu_indices(end_a - start_a, 1)
    else:
        i, j = np.indices((end_a - start_a, end_b - start_b)).reshape(2, -1)
    local = np.column_stack([i, j]).astype(np.uint32)
    return local, i + start_a, j + start_b


def _rate_terms(s, i, j) -> np.ndarray:
    """H^2 of each pair, with the operations of
    :func:`hifuku.metric.quartet_reference.rate_term`."""
    s1, s2 = s[i], s[j]
    total = s1 + s2
    diff = np.sqrt(s1) - np.sqrt(s2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.minimum(1.0, diff * diff / total)
    return np.where(total == 0.0, 0.0, rate)


def pair_squared_distances(metric, trees, *, device=None, progress=None,
                           stop=None) -> np.ndarray:
    """Return the squared quartet distance of every pair of trees.

    The trees are compared on ``hifuku.ordination.cloud_sample(trees,
    metric)``: the metric's fixed sample, or else the sample of the taxa that
    every tree holds.  Entry p is ``d^2`` of the pair (i, j), i < j, in the
    condensed order of the upper triangle: row-major, as
    ``scipy.spatial.distance.squareform`` orders it.  The device computes
    d_shape^2 in float32, and the host adds rho H^2 in float64.  Each value
    is within :func:`pair_squared_bounds` of the square of the numba
    distance.

    Parameters
    ----------
    metric : QuartetMetric
        The metric.
    trees : sequence of HifukuTree
        The trees, with ``global_leaf_indices`` set.
    device : wgpu device or None
        The device, or None for :func:`hifuku.wgsl.device.default_device`.
    progress : callable or None
        Called as ``progress(done, total)`` after each submit, with the
        number of pairs done and the number of all pairs.
    stop : callable or None
        Called after each submit that leaves pairs to do.  When it returns
        True, the function stops and raises :class:`PairsStopped`.

    Returns
    -------
    np.ndarray
        float64, shape (n (n - 1) / 2,).  Empty for fewer than two trees,
        with no dispatch.

    Raises
    ------
    PairsStopped
        If ``stop`` returns True.
    ValueError
        For the reasons of :func:`hifuku.ordination.cloud_sample`, if a tree
        does not hold a taxon of the sample, if the sample is empty, if the
        columns of one tree do not fit one storage binding, or if the
        longest path plus the sample size plus 1 is more than 2^28 (the
        condition of the float32 bound).
    """
    from hifuku.ordination import cloud_sample
    from hifuku.wgsl.device import (KernelRecord, _wgpu, compute_pipeline, record,
                                    workgroup_limit)
    trees = list(trees)
    n = len(trees)
    total = n * (n - 1) // 2
    if n < 2:
        return np.zeros(0, dtype=np.float64)
    sample = cloud_sample(trees, metric)
    N = len(sample)
    if N == 0:
        raise ValueError("the quartet pair distances need a sample with at least "
                         "one quartet")
    path_edges = max(t.n_nodes for t in trees) - 1
    if path_edges + N + 1 > QUARTET_PAIR_SIZE_LIMIT:
        raise ValueError(f"the float32 bound of the pair distances needs the longest "
                         f"path ({path_edges} edges) plus the sample size ({N}) plus 1 "
                         f"to be at most 2^28 ({QUARTET_PAIR_SIZE_LIMIT}); the size is "
                         f"{path_edges + N + 1}.")
    top, central, s = pair_columns(metric, trees, sample)
    s32 = s.astype(np.float32)

    wgpu = _wgpu()
    device = _device(device)
    storage = wgpu.BufferUsage.STORAGE
    start = time.perf_counter()
    pipeline, compiled = compute_pipeline(device, pairs_source(metric, N))
    compile_s = time.perf_counter() - start
    layout = pipeline.get_bind_group_layout(0)
    groups_max = workgroup_limit(device)
    # A pair takes 8 bytes of the pair list and 4 of the output, and each of
    # the two is one buffer in one binding.
    per_submit = max(1, min(QUARTET_PAIR_SUBMIT, _binding_limit(device) // 8))
    m = block_size(N, device)

    shape = np.empty(total, dtype=np.float64)
    done = 0
    starts = list(range(0, n, m))
    for a in starts:
        end_a = min(a + m, n)
        cols_a = device.create_buffer_with_data(
            data=_block_words(top, central, a, end_a), usage=storage)
        s_a = device.create_buffer_with_data(data=s32[a:end_a], usage=storage)
        for b in starts[starts.index(a):]:
            end_b = min(b + m, n)
            if b == a:
                cols_b, s_b = cols_a, s_a
            else:
                cols_b = device.create_buffer_with_data(
                    data=_block_words(top, central, b, end_b), usage=storage)
                s_b = device.create_buffer_with_data(data=s32[b:end_b], usage=storage)
            local, gi, gj = _block_pairs(a, end_a, b, end_b)
            where = gi * (2 * n - gi - 1) // 2 + (gj - gi - 1)
            for first in range(0, len(local), per_submit):
                chunk = local[first:first + per_submit]
                P = len(chunk)
                uploaded = time.perf_counter()
                pair_buffer = device.create_buffer_with_data(data=chunk, usage=storage)
                out = device.create_buffer(size=4 * P,
                                           usage=storage | wgpu.BufferUsage.COPY_SRC)
                members = (cols_a, cols_b, s_a, s_b, pair_buffer, out)
                group = device.create_bind_group(
                    layout=layout,
                    entries=[{"binding": i, "resource": {"buffer": buf, "offset": 0,
                                                         "size": buf.size}}
                             for i, buf in enumerate(members)])
                ran = time.perf_counter()
                encoder = device.create_command_encoder()
                compute_pass = encoder.begin_compute_pass()
                compute_pass.set_pipeline(pipeline)
                compute_pass.set_bind_group(0, group)
                x = min(P, groups_max)
                compute_pass.dispatch_workgroups(x, math.ceil(P / x))
                compute_pass.end()
                device.queue.submit([encoder.finish()])
                values = np.frombuffer(bytes(device.queue.read_buffer(out)),
                                       dtype=np.float32)
                shape[where[first:first + P]] = values
                record(KernelRecord("quartet pairs", compiled, compile_s,
                                    ran - uploaded, time.perf_counter() - ran))
                compiled, compile_s = False, 0.0
                done += P
                if progress is not None:
                    progress(done, total)
                if done < total and stop is not None and stop():
                    raise PairsStopped(f"stopped after {done} of {total} pairs")
    rho = float(metric.rho)
    if rho == 0.0:
        return shape
    i, j = np.triu_indices(n, 1)
    return (1.0 - rho) * shape + rho * _rate_terms(s, i, j)
