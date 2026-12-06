"""A walker's tree on a WebGPU device: its post-order, likelihood and fitness.

A walker's state is the archive's flat row (:func:`hifuku.walk_state.flatten_host`):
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
from hifuku.wgsl.packing import Packed, pack, wgsl_offsets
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
    if not pieces:
        return np.zeros((0, n_leaves - 1, 3), dtype=np.int32)
    return np.concatenate(pieces).reshape(M, n_leaves - 1, 3)


def exponent_limit_source() -> str:
    """Return ``exponent_limit.wgsl`` with its constant: ``past_limit``, the
    exponent check of the likelihood product."""
    return (f"const EXPONENT_LIMIT: i32 = {WGSL_PRODUCT_EXPONENT_LIMIT}i;\n"
            + (files("hifuku.wgsl") / "exponent_limit.wgsl").read_text(encoding="utf-8"))


def fitness_source(arithmetic: Arithmetic) -> str:
    """Return the float-float library, ``past_limit`` and ``fitness.wgsl``.

    ``fitness.wgsl`` holds ``fitness_of``, which forms
    ``fl32(log(h) + e ln 2)``.
    """
    header = f"const LN2: vec2<f32> = {wgsl_ff(math.log(2.0))};\n"
    return (wgsl_source(arithmetic) + "\n" + exponent_limit_source() + header
            + (files("hifuku.wgsl") / "fitness.wgsl").read_text(encoding="utf-8"))


def _inputs(codes: np.ndarray, weights: np.ndarray, freqs: np.ndarray) -> Packed:
    """The read-only inputs of the peel in one buffer: tip codes, weights, frequencies."""
    return pack({"codes": np.ascontiguousarray(codes, dtype=np.uint32).ravel(),
                 "weights": np.ascontiguousarray(weights, dtype=np.uint32),
                 "freqs": np.ascontiguousarray(freqs, dtype=np.float32)})


def peel_blocks(n_patterns: int) -> int:
    """Workgroups of the peel per walker: one per block of WGSL_WORKGROUP_SIZE
    patterns (``BLOCKS`` in the kernel)."""
    return -(-n_patterns // WGSL_WORKGROUP_SIZE)


def peel_state_words(n_leaves: int, n_patterns: int) -> int:
    """Words of the peel state per walker: one flag per node, then the subtree
    exponent of each non-root internal node and pattern.  :func:`peel_source`
    gives the peel kernel this count as ``PEEL_BLOCK``."""
    return (2 * n_leaves - 1) + max(n_leaves - 2, 1) * n_patterns


def peel_source(n_leaves: int, n_nodes: int, n_patterns: int, n_states: int) -> str:
    """Return the WGSL source of the peel kernel for one tree and alignment size.

    The peel computes in float32 and uses no float-float arithmetic, so it
    takes no arithmetic variant and binds no run-time zero.  It takes the
    number of walkers from the length of its orders binding, so that binding
    must hold exactly the walkers of its site, partial and peel-state
    bindings.  A larger orders buffer makes the extra workgroups peel walkers
    that the other buffers do not hold.
    """
    return (exponent_limit_source() + _peel_header(n_leaves, n_nodes, n_patterns, n_states)
            + (files("hifuku.wgsl") / "walker_peel.wgsl").read_text(encoding="utf-8"))


def _peel_header(n_leaves: int, n_nodes: int, n_patterns: int, n_states: int) -> str:
    """The constants that the peel kernel reads."""
    floor_mantissa, floor_exponent = math.frexp(_SITE_L_FLOOR)
    # The layout depends only on the sizes, so zeros of those sizes give it.
    layout = _inputs(np.zeros(n_leaves * n_patterns), np.zeros(n_patterns),
                     np.zeros(n_states))
    header = (f"const N_STATES: u32 = {n_states}u;\n"
              f"const N_LEAVES: u32 = {n_leaves}u;\n"
              f"const N_NODES: u32 = {n_nodes}u;\n"
              f"const N_INNER: u32 = {max(n_leaves - 2, 1)}u;\n"
              f"const N_PATTERNS: u32 = {n_patterns}u;\n"
              f"const PEEL_BLOCK: u32 = {peel_state_words(n_leaves, n_patterns)}u;\n"
              f"const BLOCKS: u32 = {peel_blocks(n_patterns)}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n"
              f"const AMINO: bool = {'true' if n_states == 20 else 'false'};\n"
              f"const FF_LOW_PART_MIN: f32 = {wgsl_f32(FF_LOW_PART_MIN)};\n"
              f"const FLOOR: vec2<f32> = {wgsl_ff(floor_mantissa)};\n"
              f"const FLOOR_EXPONENT: i32 = {floor_exponent}i;\n"
              + wgsl_offsets(layout, "INPUT"))
    return header


#: Bytes of one site value as the peel writes it: high part, low part,
#: exponent and flag.
SITE_BYTES = 16


def product_source(n_leaves: int, n_patterns: int, n_states: int,
                   arithmetic: Arithmetic) -> str:
    """Return the WGSL source of the kernel that forms each walker's fitness
    from the site values that the peel writes."""
    layout = _inputs(np.zeros(n_leaves * n_patterns), np.zeros(n_patterns),
                     np.zeros(n_states))
    header = (f"const N_PATTERNS: u32 = {n_patterns}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n"
              f"const FF_LOW_PART_MIN: f32 = {wgsl_f32(FF_LOW_PART_MIN)};\n"
              + wgsl_offsets(layout, "INPUT"))
    return (fitness_source(arithmetic) + header
            + (files("hifuku.wgsl") / "walker_product.wgsl").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class _PeelSetup:
    """The inputs of the peel for a batch of walkers, and how to split it."""

    source: str
    product: str              # the source of the product kernel
    inputs: Packed
    orders: np.ndarray        # int32 (M, n_leaves - 1, 3)
    lengths: np.ndarray       # float32 (M, n_nodes); the root's length is zero
    n_leaves: int
    n_nodes: int
    n_patterns: int
    per_partials: int         # bytes of partials per walker
    per_state: int            # bytes of the peel state (flags, exponents) per walker
    most: int                 # walkers per dispatch


def _peel_setup(states: np.ndarray, leaf_rows: np.ndarray, alignment, model,
                arithmetic: Arithmetic) -> _PeelSetup:
    """Check the walkers and prepare the inputs of the peel.

    Raises
    ------
    ValueError
        As :func:`walker_fitness` states.
    """
    M, n_nodes = states.shape[0], states.shape[1] // 4
    n_leaves = (n_nodes + 1) // 2
    if n_leaves < 3:
        raise ValueError(f"a tree of {n_leaves} leaves has no internal node to peel.")
    leaf_rows = np.asarray(leaf_rows)
    if leaf_rows.shape != (n_leaves,):
        raise ValueError(f"leaf_rows holds {leaf_rows.size} rows; a tree of {n_leaves} "
                         f"leaves needs one row per leaf.")
    S = model.n_states
    codes = alignment.patterns[leaf_rows]
    n_patterns = codes.shape[1]
    inputs = _inputs(codes, alignment.weights, model.freqs)
    orders = walker_orders(states, n_leaves) if M else np.zeros((0, n_leaves - 1, 3), np.int32)
    # The root's length is not an edge; its matrix is never read.
    lengths = states[:, 3 * n_nodes:].copy()
    lengths[:, n_nodes - 1] = 0.0
    per_partials = max(n_leaves - 2, 1) * S * n_patterns * 4
    per_matrices = n_nodes * S * S * 4
    limit = storage_limit()
    per_state = peel_state_words(n_leaves, n_patterns) * 4
    fit = min(limit // per_partials, limit // per_matrices, limit // per_state)
    if fit < 1:
        raise ValueError(
            f"one walker of a {n_leaves}-taxon tree and {n_patterns} patterns needs "
            f"{max(per_partials, per_matrices, per_state)} bytes in one binding, more "
            f"than the storage limit of {limit} bytes of the device.")
    blocks = peel_blocks(n_patterns)
    if blocks > workgroup_limit():
        raise ValueError(
            f"the peel of one walker of {n_patterns} patterns needs {blocks} "
            f"workgroups in one dispatch, more than the limit of {workgroup_limit()} "
            f"workgroups of the device.")
    return _PeelSetup(peel_source(n_leaves, n_nodes, n_patterns, S),
                      product_source(n_leaves, n_patterns, S, arithmetic), inputs,
                      orders, lengths, n_leaves, n_nodes, n_patterns, per_partials,
                      per_state, min(fit, workgroup_limit() // blocks))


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
    :func:`hifuku.precision.walker_fitness_error`, except for a tree that
    gives a pattern the likelihood zero.  Both engines then floor the scaled
    site likelihood, but they scale it differently, so the floored values
    differ by design.

    Raises
    ------
    ValueError
        If the tree has fewer than three leaves, if ``leaf_rows`` does not
        hold one row per leaf, if one walker's partials or matrices need more
        than the storage limit of the device, or if an exponent of a walker's
        product passes the limit of the kernel.
    """
    if arithmetic is None:
        from hifuku.wgsl.likelihood import choose_arithmetic
        arithmetic = choose_arithmetic()
    states = np.ascontiguousarray(states, dtype=np.float32)
    M = states.shape[0]
    setup = _peel_setup(states, leaf_rows, alignment, model, arithmetic)
    if M == 0:
        return WalkerResult(np.zeros(0, np.float32), np.zeros((0, 2), np.float32),
                            np.zeros(0, np.int32))
    pieces = []
    for first in range(0, M, setup.most):
        count = min(setup.most, M - first)
        pmat = transition_matrices_ff(model, setup.lengths[first:first + count].ravel(),
                                      arithmetic)
        # One row of site values per walker, and one peel workgroup per walker
        # and block of patterns.  The peel state starts as zeros, so the peel
        # computes every node.
        sites = run_kernel(setup.source, [setup.inputs.words,
                                          setup.orders[first:first + count].ravel(),
                                          pmat.ravel()],
                           SITE_BYTES * setup.n_patterns * count,
                           count * peel_blocks(setup.n_patterns), None,
                           scratch=(setup.per_partials * count,
                                    setup.per_state * count), name="walker peel")
        raw = run_kernel(setup.product, [setup.inputs.words,
                                         np.frombuffer(sites, dtype=np.uint32)],
                         _OUT.itemsize * count, count, arithmetic, name="walker product")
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
