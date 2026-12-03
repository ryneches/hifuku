"""A walker's tree on a WebGPU device: its post-order, likelihood and fitness.

A walker's state is the archive's flat row (:func:`hifuku.gpu_walk.flatten_host`):
float32 parent, left child, right child and edge length of each node, with -1
for none, and the root at node ``n_nodes - 1``.  The kernels here compute from
it what the CUDA walk kernel computes after every move, each as its own
kernel so that each can be timed and replaced.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from hifuku.constants import (
    FF_LOW_PART_MIN,
    WGSL_PRODUCT_EXPONENT_LIMIT,
    WGSL_WORKGROUP_SIZE,
    _SITE_L_FLOOR,
)
from hifuku.wgsl.arithmetic import Arithmetic, wgsl_source
from hifuku.wgsl.device import run_kernel, storage_limit, workgroup_limit
from hifuku.wgsl.library import wgsl_f32, wgsl_ff
from hifuku.wgsl.pmat import transition_matrices_ff

# One walker's output of the peel kernel, as the kernel writes it.
_OUT = np.dtype([("hi", "<f4"), ("lo", "<f4"), ("exponent", "<i4"), ("flag", "<u4"),
                 ("fitness", "<f4"), ("unused", "<u4", (3,))])


@dataclass(frozen=True)
class WalkerResult:
    """The device's fitness of each walker, and the product it came from.

    ``fitness`` is float32 ``(M,)``.  ``product`` is float32 ``(M, 2)``, the
    high part in [1/2, 1) and the low part, and ``exponent`` is int32
    ``(M,)``, so that the likelihood is ``(hi + lo) 2^exponent``.
    """

    fitness: np.ndarray
    product: np.ndarray
    exponent: np.ndarray

    @property
    def log_likelihood(self) -> np.ndarray:
        """The log of the product, formed on the host in float64."""
        mantissa = self.product[:, 0].astype(np.float64) + self.product[:, 1].astype(np.float64)
        return np.log(mantissa) + self.exponent.astype(np.float64) * math.log(2.0)


def traversal_source(n_leaves: int, n_nodes: int) -> str:
    """Return the WGSL source of the traversal kernel for one tree size."""
    header = (f"const N_NODES: u32 = {n_nodes}u;\n"
              f"const N_LEAVES: u32 = {n_leaves}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n")
    return header + (files("hifuku.wgsl") / "traversal.wgsl").read_text(encoding="utf-8")


def walker_orders(states: np.ndarray, n_leaves: int) -> np.ndarray:
    """Return each walker's post-order, computed on the device.

    ``states`` is float32 ``(M, 4 n_nodes)``.  The result is int32
    ``(M, n_leaves - 1, 3)``: rows ``(node, left, right)``, non-root internal
    nodes first and the root last, in the order of the CUDA walk's
    depth-first search.

    Raises
    ------
    ValueError
        If one walker's state needs more than the storage limit of the
        device.
    """
    states = np.ascontiguousarray(states, dtype=np.float32)
    M, n_nodes = states.shape[0], states.shape[1] // 4
    source = traversal_source(n_leaves, n_nodes)
    rows = (n_leaves - 1) * 3
    pieces = []
    # The state row is the largest binding per walker: 4 n_nodes float32
    # values, against 2 n_nodes int32 stack entries and the order rows.
    per_walker = 16 * n_nodes
    fit = storage_limit() // per_walker
    if fit < 1:
        raise ValueError(f"one walker of {n_nodes} nodes needs {per_walker} bytes in one "
                         f"binding, more than the storage limit of {storage_limit()} "
                         f"bytes of the device.")
    # One invocation per walker, and one dispatch holds at most
    # workgroup_limit() groups of WGSL_WORKGROUP_SIZE invocations.
    most = min(fit, workgroup_limit() * WGSL_WORKGROUP_SIZE)
    for first in range(0, M, most):
        part = states[first:first + most]
        raw = run_kernel(source, [part], 4 * rows * len(part),
                         -(-len(part) // WGSL_WORKGROUP_SIZE),
                         scratch=(8 * n_nodes * len(part),), name="walker orders")
        pieces.append(np.frombuffer(raw, dtype=np.int32))
    return np.concatenate(pieces).reshape(M, n_leaves - 1, 3)


def fitness_source(arithmetic: Arithmetic) -> str:
    """Return the float-float library and ``fitness.wgsl`` with its constants.

    ``fitness.wgsl`` holds ``past_limit``, the exponent check of the product,
    and ``fitness_of``, which forms ``fl32(log(h) + e ln 2)``.
    """
    header = (f"const EXPONENT_LIMIT: i32 = {WGSL_PRODUCT_EXPONENT_LIMIT}i;\n"
              f"const LN2: vec2<f32> = {wgsl_ff(math.log(2.0))};\n")
    return (wgsl_source(arithmetic) + "\n" + header
            + (files("hifuku.wgsl") / "fitness.wgsl").read_text(encoding="utf-8"))


def peel_source(n_leaves: int, n_nodes: int, n_patterns: int, n_states: int,
                arithmetic: Arithmetic) -> str:
    """Return the WGSL source of the peel kernel for one tree and alignment size."""
    floor_mantissa, floor_exponent = math.frexp(_SITE_L_FLOOR)
    header = (f"const N_STATES: u32 = {n_states}u;\n"
              f"const N_LEAVES: u32 = {n_leaves}u;\n"
              f"const N_NODES: u32 = {n_nodes}u;\n"
              f"const N_INNER: u32 = {max(n_leaves - 2, 1)}u;\n"
              f"const N_PATTERNS: u32 = {n_patterns}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n"
              f"const AMINO: bool = {'true' if n_states == 20 else 'false'};\n"
              f"const FF_LOW_PART_MIN: f32 = {wgsl_f32(FF_LOW_PART_MIN)};\n"
              f"const FLOOR: vec2<f32> = {wgsl_ff(floor_mantissa)};\n"
              f"const FLOOR_EXPONENT: i32 = {floor_exponent}i;\n")
    return (fitness_source(arithmetic) + header
            + (files("hifuku.wgsl") / "walker_peel.wgsl").read_text(encoding="utf-8"))


def walker_fitness(states: np.ndarray, leaf_rows: np.ndarray, alignment, model,
                   arithmetic: Arithmetic | None = None) -> WalkerResult:
    """Return each walker's log-likelihood fitness, computed on the device.

    ``states`` is float32 ``(M, 4 n_nodes)`` in the archive's layout, with
    every walker's leaves in one order, and ``leaf_rows[k]`` is the alignment
    row of leaf ``k``.  The device orders each tree, rebuilds its transition
    matrices in float-float (:func:`hifuku.wgsl.pmat.transition_matrices_ff`),
    peels every pattern, multiplies the weighted site values in float-float
    and forms the fitness from the product.  The distance from the CUDA
    engine's fitness for the same tree is within
    :func:`hifuku.precision.walker_fitness_error`.

    Raises
    ------
    ValueError
        If the tree has fewer than three leaves, if one walker's partials or
        matrices need more than the storage limit of the device, or if an
        exponent of a walker's product passes the limit of the kernel.
    """
    if arithmetic is None:
        from hifuku.wgsl.likelihood import choose_arithmetic
        arithmetic = choose_arithmetic()
    states = np.ascontiguousarray(states, dtype=np.float32)
    M, n_nodes = states.shape[0], states.shape[1] // 4
    n_leaves = (n_nodes + 1) // 2
    if n_leaves < 3:
        raise ValueError(f"a tree of {n_leaves} leaves has no internal node to peel.")
    S = model.n_states
    codes = np.ascontiguousarray(alignment.patterns[np.asarray(leaf_rows)], dtype=np.uint32)
    n_patterns = codes.shape[1]
    weights = np.ascontiguousarray(alignment.weights, dtype=np.uint32)
    freqs = model.freqs.astype(np.float32)
    orders = walker_orders(states, n_leaves)
    # The root's length is not an edge; its matrix is never read.
    lengths = states[:, 3 * n_nodes:].copy()
    lengths[:, n_nodes - 1] = 0.0
    per_partials = max(n_leaves - 2, 1) * S * n_patterns * 4
    per_matrices = n_nodes * S * S * 4
    limit = storage_limit()
    fit = min(limit // per_partials, limit // per_matrices)
    if fit < 1:
        raise ValueError(
            f"one walker of a {n_leaves}-taxon tree and {n_patterns} patterns needs "
            f"{max(per_partials, per_matrices)} bytes in one binding, more than the "
            f"storage limit of {limit} bytes of the device.")
    most = min(fit, workgroup_limit())
    source = peel_source(n_leaves, n_nodes, n_patterns, S, arithmetic)
    pieces = []
    for first in range(0, M, most):
        count = min(most, M - first)
        pmat = transition_matrices_ff(model, lengths[first:first + count].ravel(), arithmetic)
        raw = run_kernel(source, [codes.ravel(), weights, freqs,
                                  orders[first:first + count].ravel(), pmat.ravel()],
                         _OUT.itemsize * count, count, arithmetic,
                         scratch=(per_partials * count,), name="walker peel")
        pieces.append(np.frombuffer(raw, dtype=_OUT))
    out = np.concatenate(pieces)
    flagged = np.flatnonzero(out["flag"])
    if flagged.size:
        raise ValueError(
            f"walker {int(flagged[0])}: an exponent of its likelihood product passed "
            f"{WGSL_PRODUCT_EXPONENT_LIMIT} in magnitude, beyond which the kernel's "
            f"integer sums can overflow.")
    return WalkerResult(out["fitness"].copy(),
                        np.stack([out["hi"], out["lo"]], axis=1),
                        out["exponent"].copy())
