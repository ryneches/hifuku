"""Transition matrices rebuilt on a WebGPU device, in float-float.

The CUDA engine rebuilds each matrix in float64 by the exp form
``P = D^(-1/2) U diag(exp(lambda t)) U^T D^(1/2)``.  WGSL has no float64, and
in float32 the exp form loses the small entries of short branches to
cancellation.  This module uses the expm1 form
``P = I + D^(-1/2) U diag(expm1(lambda t)) U^T D^(1/2)``, whose terms for an
off-diagonal entry scale with ``t`` as the entry does, and computes it in
float-float.  It is a correctness baseline, not a fast kernel.
"""
from __future__ import annotations

from importlib.resources import files

import numpy as np

from hifuku.constants import WGSL_WORKGROUP_SIZE
from hifuku.wgsl.arithmetic import Arithmetic
from hifuku.wgsl.device import run_kernel, storage_limit, workgroup_limit
from hifuku.wgsl.library import expm1_source
from hifuku.wgsl.packing import pack, wgsl_offsets

#: The most states the kernel's workgroup array holds.
_MAX_STATES = 20


def _split(values) -> tuple:
    """The high and low float32 parts of float64 values."""
    values = np.asarray(values, dtype=np.float64)
    hi = values.astype(np.float32)
    return hi, (values - hi.astype(np.float64)).astype(np.float32)


def _model_buffer(model):
    U_hi, U_lo = _split(model.U)
    lam_hi, lam_lo = _split(model.eigvals)
    R_hi, R_lo = _split(model.inv_sqrt_pi[:, None] * model.sqrt_pi[None, :])
    return pack({"u_hi": U_hi, "u_lo": U_lo, "lambda_hi": lam_hi, "lambda_lo": lam_lo,
                 "r_hi": R_hi, "r_lo": R_lo})


def kernel_source(model, packed, arithmetic: Arithmetic, masked: bool = False) -> str:
    """Return the WGSL source of the rebuild for ``model``'s number of states.

    A ``masked`` rebuild has a fourth binding, ``rebuild``, one word per
    matrix, and leaves a matrix whose word is zero as it is.  WGSL counts a
    reference in code that never runs as a use of a binding, so the binding and
    its test appear only in the masked source.
    """
    header = (f"const S: u32 = {model.n_states}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n")
    kernel = (files("hifuku.wgsl") / "pmat.wgsl").read_text(encoding="utf-8")
    if masked:
        header += "@group(0) @binding(3) var<storage, read> rebuild: array<u32>;\n"
        marker = "    let t = lengths[b];\n"
        if marker not in kernel:
            raise RuntimeError("pmat.wgsl has no line that reads the length, where the "
                               "masked rebuild puts its test")
        kernel = kernel.replace(marker, "    if (rebuild[b] == 0u) { return; }\n" + marker)
    return expm1_source(arithmetic) + header + wgsl_offsets(packed, "MODEL") + kernel


def transition_matrices_ff(model, edge_lengths: np.ndarray,
                           arithmetic: Arithmetic | None = None) -> np.ndarray:
    """Return the float32 transition matrix of each edge length, ``(B, S, S)``.

    Each entry is the float-float value of the expm1 form rounded to float32
    and clamped at zero.  Its error before the rounding is within
    :func:`hifuku.precision.transition_matrix_error` of the value for the
    model's float64 eigensystem.  ``arithmetic=None`` uses
    :func:`hifuku.wgsl.likelihood.choose_arithmetic`.

    Raises
    ------
    ValueError
        If the model has more than 20 states, or if the matrices need more
        bytes than one storage binding of the device holds.
    """
    if model.n_states > _MAX_STATES:
        raise ValueError(f"the kernel holds at most {_MAX_STATES} states; the model "
                         f"has {model.n_states}.")
    if arithmetic is None:
        from hifuku.wgsl.likelihood import choose_arithmetic
        arithmetic = choose_arithmetic()
    lengths = np.ascontiguousarray(edge_lengths, dtype=np.float32).ravel()
    S, B = model.n_states, lengths.size
    if B == 0:
        return np.zeros((0, S, S), dtype=np.float32)
    per_matrix = 4 * S * S
    if B * per_matrix > storage_limit():
        raise ValueError(f"{B} matrices of {S} states need {B * per_matrix} bytes, more "
                         f"than the storage limit of {storage_limit()} bytes of the device.")
    packed = _model_buffer(model)
    source = kernel_source(model, packed, arithmetic)
    pieces = []
    # One workgroup per matrix, and one dispatch holds at most
    # workgroup_limit() groups.
    most = workgroup_limit()
    for first in range(0, B, most):
        part = lengths[first:first + most]
        raw = run_kernel(source, [packed.words, part], per_matrix * part.size, part.size,
                         arithmetic, name="transition matrices")
        pieces.append(np.frombuffer(raw, dtype=np.float32))
    return np.concatenate(pieces).reshape(B, S, S)
