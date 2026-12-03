"""The walk's moves on a WebGPU device.

The CUDA walk applies one move per step on thread 0: it draws the move kind
and its parameters from the walker's xoroshiro128+ generator and applies a
prune-regraft, a nearest-neighbor interchange, a branch slide or a branch
scale.  This module does the same, so that from identical states and generator
words the topology of every step is bit-identical to the CUDA walk's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from hifuku.constants import (
    WGSL_WORKGROUP_SIZE,
    _BOX_MULLER_U_FLOOR,
    _MIN_SPLIT_EDGE,
    _P_NNI_SWAP_LEFT,
)
from hifuku.wgsl.arithmetic import Arithmetic
from hifuku.wgsl.device import run_kernel, storage_limit, workgroup_limit
from hifuku.wgsl.library import expm1_source, library, wgsl_f32, wgsl_ff

#: The flags a step reports: a prune-regraft that left the tree unchanged, a
#: prune whose parent was the root, a graft onto the pruned node's sibling, and
#: a half edge raised to the floor.
REFUSED, ROOT_CHILD, ONTO_SIBLING, HALF_FLOOR = 1, 2, 4, 8


@dataclass(frozen=True)
class MoveResult:
    """Every step of a walk on the device.

    ``state`` is float32 ``(M, K, 4 n_nodes)``, each step's tree in the
    walker's own numbering.  ``move``, ``n_changed`` and ``flags`` are int32
    ``(M, K)``: the move kind (0 SPR, 1 NNI, 2 slide, 3 scale), the count of
    changed edges (3, or -1 when a scale changed every edge), and the flags
    :data:`REFUSED`, :data:`ROOT_CHILD`, :data:`ONTO_SIBLING` and
    :data:`HALF_FLOOR`.  ``changed`` is int32 ``(M, K, 3)``, the nodes whose
    edge holds a new length, -1 for none.  ``rng_states`` is uint64 ``(M, 2)``,
    each walker's generator state after the walk, ``s0`` then ``s1``.
    """

    state: np.ndarray
    move: np.ndarray
    n_changed: np.ndarray
    changed: np.ndarray
    flags: np.ndarray
    rng_states: np.ndarray


def draws_source(arithmetic: Arithmetic, scale_width: float) -> str:
    """Return the WGSL source of the walk's normal draw and scale factor.

    It holds the float-float library of ``arithmetic`` with ``ff_expm1``, the
    constants of the draws and ``draws.wgsl``.

    Raises
    ------
    ValueError
        If ``scale_width`` exceeds 1, beyond which the argument of the scale
        factor can leave the domain of ``ff_expm1``.
    """
    if not 0.0 <= scale_width <= 1.0:
        raise ValueError(f"the scale width {scale_width!r} is outside [0, 1], the range "
                         f"for which the scale factor's float-float exp is bounded.")
    pi_below = float(np.nextafter(np.float32(math.pi), np.float32(0.0)))
    constants = (f"const BOX_MULLER_FLOOR: f32 = {wgsl_f32(float(np.float32(_BOX_MULLER_U_FLOOR)))};\n"
                 f"const TWO_PI: f32 = {wgsl_f32(float(np.float32(2.0 * math.pi)))};\n"
                 f"const PI_BELOW: f32 = {wgsl_f32(pi_below)};\n"
                 f"const SCALE_WIDTH: vec2<f32> = {wgsl_ff(float(scale_width))};\n")
    return (expm1_source(arithmetic) + constants
            + (files("hifuku.wgsl") / "draws.wgsl").read_text(encoding="utf-8"))


def _f32(value: float) -> str:
    return wgsl_f32(float(np.float32(value)))


def moves_source(n_leaves: int, K: int, params, arithmetic: Arithmetic) -> str:
    """Return the WGSL source of the move kernel for one tree size and move mix.

    The thresholds, the slide's step and the swap probability are the float32
    values the CUDA walk compares and multiplies with.
    """
    n_nodes = 2 * n_leaves - 1
    spr, nni, slide = params.move_thresholds
    header = (f"const N_LEAVES: u32 = {n_leaves}u;\n"
              f"const N_NODES: u32 = {n_nodes}u;\n"
              f"const K_STEPS: u32 = {K}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n"
              f"const SCRATCH: u32 = {_scratch_words(n_leaves)}u;\n"
              f"const OUT_STRIDE: u32 = {_out_words(n_leaves, K)}u;\n"
              f"const SPR_T: f32 = {_f32(spr)};\n"
              f"const NNI_T: f32 = {_f32(nni)};\n"
              f"const SLIDE_T: f32 = {_f32(slide)};\n"
              f"const SIGMA: f32 = {_f32(params.sigma_slide)};\n"
              f"const NNI_LEFT: f32 = {_f32(_P_NNI_SWAP_LEFT)};\n"
              f"const MIN_SPLIT: vec2<f32> = {wgsl_ff(_MIN_SPLIT_EDGE)};\n")
    return (draws_source(arithmetic, float(params.scale_width)) + library("xoroshiro") + header
            + (files("hifuku.wgsl") / "moves.wgsl").read_text(encoding="utf-8"))


def _scratch_words(n_leaves: int) -> int:
    """Words of scratch per walker: links, lengths, counts, marks, stacks, order."""
    return 8 * (2 * n_leaves - 1) + 3 * (n_leaves - 1)


def _out_words(n_leaves: int, K: int) -> int:
    """Words of output per walker: each step's state and record, then the generator."""
    return K * (4 * (2 * n_leaves - 1) + 8) + 4


def walk_moves(states: np.ndarray, rng_states: np.ndarray, K: int, params,
               arithmetic: Arithmetic | None = None) -> MoveResult:
    """Apply ``K`` moves to each walker on the device, as the CUDA walk does.

    ``states`` is float32 ``(M, 4 n_nodes)`` in the archive's layout, with the
    root at node ``n_nodes - 1``.  ``rng_states`` is each walker's
    xoroshiro128+ state, uint64 ``(M, 2)``, ``s0`` then ``s1``.  ``params``
    gives the move mix, the slide's step and the scale width, as an
    :class:`hifuku.params.ArchiveParams` does.  From the same states and
    generator words the topology of every step is bit-identical to the CUDA
    walk's; the lengths a slide or a scale writes agree within the bounds of
    :func:`hifuku.precision.normal_draw_error` and
    :func:`hifuku.precision.scale_factor_band`.

    Raises
    ------
    ValueError
        If one walker's output or scratch needs more than the storage limit
        of the device, or if the scale width exceeds 1.
    """
    if arithmetic is None:
        from hifuku.wgsl.likelihood import choose_arithmetic
        arithmetic = choose_arithmetic()
    states = np.ascontiguousarray(states, dtype=np.float32)
    M, n_nodes = states.shape[0], states.shape[1] // 4
    n_leaves = (n_nodes + 1) // 2
    words = np.asarray(rng_states, dtype=np.uint64)
    rng = np.ascontiguousarray(np.stack([words[:, 0] & 0xFFFFFFFF, words[:, 0] >> 32,
                                         words[:, 1] & 0xFFFFFFFF, words[:, 1] >> 32],
                                        axis=1).astype(np.uint32))
    out_words = _out_words(n_leaves, K)
    per_walker = 4 * max(out_words, _scratch_words(n_leaves), 4 * n_nodes)
    fit = storage_limit() // per_walker
    if fit < 1:
        raise ValueError(f"one walker of {n_nodes} nodes and {K} steps needs {per_walker} "
                         f"bytes in one binding, more than the storage limit of "
                         f"{storage_limit()} bytes.")
    most = min(fit, workgroup_limit() * WGSL_WORKGROUP_SIZE)
    source = moves_source(n_leaves, K, params, arithmetic)
    pieces = []
    for first in range(0, M, most):
        part = states[first:first + most]
        count = len(part)
        raw = run_kernel(source, [part, rng[first:first + count]], 4 * out_words * count,
                         -(-count // WGSL_WORKGROUP_SIZE), arithmetic,
                         scratch=(4 * _scratch_words(n_leaves) * count,), name="walker moves")
        pieces.append(np.frombuffer(raw, dtype=np.uint32).reshape(count, out_words))
    out = np.concatenate(pieces) if pieces else np.zeros((0, out_words), np.uint32)
    steps = out[:, :K * (4 * n_nodes + 8)].reshape(M, K, 4 * n_nodes + 8)
    record = steps[:, :, 4 * n_nodes:].view(np.int32)
    tail = out[:, K * (4 * n_nodes + 8):].astype(np.uint64)
    return MoveResult(state=steps[:, :, :4 * n_nodes].view(np.float32).copy(),
                      move=record[:, :, 0].copy(), n_changed=record[:, :, 1].copy(),
                      changed=record[:, :, 2:5].copy(), flags=record[:, :, 5].copy(),
                      rng_states=np.stack([tail[:, 0] | (tail[:, 1] << np.uint64(32)),
                                           tail[:, 2] | (tail[:, 3] << np.uint64(32))], axis=1))
