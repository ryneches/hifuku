"""Felsenstein pruning on a WebGPU device.

The pruning kernel runs one invocation per site pattern, with float32
partials scaled by powers of two, and returns each pattern's scaled site
likelihood and its integer exponent.  It uses no float-float arithmetic.  The
host takes the float64 log, as the CPU engine does, so the two engines'
per-pattern values differ only by the rounding of the partials, which
:func:`hifuku.precision.pruning_log_error` bounds.

This module needs the extra ``hifuku[wgsl]``.

Ref: felsenstein1981pruning.
"""
from __future__ import annotations

import math
from importlib.resources import files

import numpy as np

from hifuku.constants import FF_LOW_PART_MIN, WGSL_WORKGROUP_SIZE, _SITE_L_FLOOR
from hifuku.pruning import _leaf_rows
from hifuku.wgsl.arithmetic import Arithmetic, wgsl_source
from hifuku.wgsl.device import run_kernel, storage_limit

#: The precision of each quantity this engine returns, as an engine records it.
PRECISION: dict = {"logL": "float32"}

# The largest workgroup count in one dimension of a dispatch, the WebGPU
# default limit.
_MAX_WORKGROUPS = 65535
# One group product of the product kernel, as the kernel writes it.
_PART = np.dtype([("hi", "<f4"), ("lo", "<f4"), ("exponent", "<i4"), ("unused", "<i4")])
# Every exponent in the product kernel is an i32.  The host refuses an input
# whose exponents could reach this magnitude.
_EXPONENT_LIMIT = 2 ** 30


def transition_matrices(tree, model) -> np.ndarray:
    """Return the float32 transition matrix of the edge above each node.

    The root row is zero.  Each matrix is ``model.p_t`` cast to float32, as
    the CPU engine computes it.
    """
    P = np.zeros((tree.n_nodes, model.n_states, model.n_states), dtype=np.float32)
    for b in range(tree.n_nodes - 1):
        P[b] = model.p_t(float(tree.edge_len[b])).astype(np.float32)
    return P


def _source(tree, model) -> str:
    header = (f"const N_STATES: u32 = {model.n_states}u;\n"
              f"const N_LEAVES: u32 = {tree.n_leaves}u;\n"
              f"const AMINO: bool = {'true' if model.n_states == 20 else 'false'};\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n")
    return header + (files("hifuku.wgsl") / "pruning.wgsl").read_text(encoding="utf-8")


def _order(tree) -> np.ndarray:
    nodes = [int(k) for k in tree.node_order] + [int(tree.root)]
    return np.array([(k, tree.left_child[k], tree.right_child[k]) for k in nodes],
                    dtype=np.uint32).ravel()


def site_values(tree, alignment, model, *, p_matrices=None, chunk_patterns=None) -> np.ndarray:
    """Return each pattern's scaled site likelihood and its exponent.

    Returns float32 ``(n_patterns, 2)``.  Column 0 holds ``L`` and column 1
    holds the integer ``E``, so that the site likelihood is ``L * 2**E``.  The
    patterns run in chunks that fit the storage limit of the device, of at
    most ``chunk_patterns`` patterns when it is given.  ``p_matrices``
    replaces the transition matrices of :func:`transition_matrices`.

    Raises
    ------
    ValueError
        If the model does not fit the alignment, a tree leaf is not in the
        alignment, or the partials of one pattern do not fit the storage
        limit of the device.
    """
    rows = _leaf_rows(tree, alignment, model)
    P = transition_matrices(tree, model) if p_matrices is None else p_matrices
    codes = alignment.patterns[rows].astype(np.uint32)
    n_patterns = codes.shape[1]
    inner = tree.n_nodes - 1 - tree.n_leaves
    per_pattern = max(inner, 1) * model.n_states * 4
    limit = storage_limit()
    fit = limit // per_pattern
    if fit < 1:
        raise ValueError(
            f"the partials of one pattern of a {tree.n_leaves}-taxon tree need "
            f"{per_pattern} bytes, more than the storage limit of {limit} bytes "
            f"of the device.")
    chunk = min(fit, _MAX_WORKGROUPS * WGSL_WORKGROUP_SIZE,
                chunk_patterns if chunk_patterns else n_patterns)
    code = _source(tree, model)
    order = _order(tree)
    pmat = np.ascontiguousarray(P, dtype=np.float32).ravel()
    freqs = model.freqs.astype(np.float32)
    out = np.empty((n_patterns, 2), dtype=np.float32)
    for start in range(0, n_patterns, chunk):
        part = np.ascontiguousarray(codes[:, start:start + chunk])
        n = part.shape[1]
        raw = run_kernel(code, [part.ravel(), order, pmat, freqs,
                                np.array([n, inner], dtype=np.uint32)],
                         8 * n, math.ceil(n / WGSL_WORKGROUP_SIZE),
                         scratch=[per_pattern * n])
        out[start:start + n] = np.frombuffer(raw, dtype=np.float32).reshape(n, 2)
    return out


def pattern_log_likelihoods(tree, alignment, model, *, p_matrices=None) -> np.ndarray:
    """Return the log-likelihood of each site pattern, computed on the device.

    The host takes ``log(L) + E log 2`` in float64.  A site likelihood below
    ``_SITE_L_FLOOR`` becomes the floor, so a pattern of likelihood zero gives
    a finite value.  The CPU engine applies the floor to the scaled value, so
    the two engines do not agree on such a pattern.

    Returns float64 ``(n_patterns,)``.
    """
    values = site_values(tree, alignment, model, p_matrices=p_matrices)
    scaled = values[:, 0].astype(np.float64)
    exponent = values[:, 1].astype(np.float64)
    with np.errstate(divide="ignore"):
        logs = np.log(scaled) + exponent * math.log(2.0)
    return np.maximum(logs, math.log(_SITE_L_FLOOR))


def product_kernel_source(library: str) -> str:
    """Return the WGSL source of the product kernel after a float-float library."""
    header = (f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n"
              f"const FF_LOW_PART_MIN: f32 = {_wgsl_float(FF_LOW_PART_MIN)};\n")
    return (library + "\n" + header
            + (files("hifuku.wgsl") / "product.wgsl").read_text(encoding="utf-8"))


def _wgsl_float(value: float) -> str:
    """A WGSL hexadecimal f32 literal for a power of two."""
    mantissa, exponent = math.frexp(value)
    if mantissa != 0.5:
        raise ValueError(f"{value!r} is not a power of two")
    return f"0x1p{exponent - 1}f"


def normalized_sites(values: np.ndarray) -> np.ndarray:
    """Return each site value as ``(m, E)``, with ``m`` in [1/2, 1), floored.

    ``values`` holds ``(L, E)`` per pattern, for the site likelihood ``L 2^E``.
    A value below ``_SITE_L_FLOOR``, zero included, becomes the floor.
    """
    scaled = values[:, 0].astype(np.float64)
    exponent = values[:, 1].astype(np.float64)
    m, e = np.frexp(scaled)
    with np.errstate(divide="ignore", invalid="ignore"):
        low = (scaled <= 0.0) | (np.log(scaled) + exponent * math.log(2.0)
                                 < math.log(_SITE_L_FLOOR))
    floor_m, floor_e = math.frexp(_SITE_L_FLOOR)
    m = np.where(low, floor_m, m)
    exponent = np.where(low, floor_e, exponent + e)
    return np.stack([m.astype(np.float32), exponent.astype(np.float32)], axis=1)


def host_log_product(sites: np.ndarray, weights: np.ndarray) -> float:
    """Return the host's float64 ``sum w_p log(m_p 2^E_p)`` on normalized sites."""
    norm = normalized_sites(sites)
    return math.fsum(float(w) * (math.log(float(m)) + float(e) * math.log(2.0))
                     for (m, e), w in zip(norm, weights))


def run_product(source: str, sites: np.ndarray, weights: np.ndarray,
                arithmetic: Arithmetic) -> float:
    """Run a product kernel on normalized sites, and return ``sum w_p log(site_p)``.

    Raises
    ------
    ValueError
        If an exponent in the kernel could reach the range of an i32.
    """
    n = len(sites)
    w = np.ascontiguousarray(weights, dtype=np.uint32)
    reach = (np.abs(sites[:, 1].astype(np.float64)) + 1.0) * 2.0 * np.maximum(w, 1)
    groups = -(-n // WGSL_WORKGROUP_SIZE)
    per_group = np.add.reduceat(reach, np.arange(0, n, WGSL_WORKGROUP_SIZE))
    if max(reach.max(), per_group.max()) >= _EXPONENT_LIMIT:
        raise ValueError(
            f"an exponent of the product could reach {_EXPONENT_LIMIT}, past the "
            f"range that the kernel holds.  Split the patterns.")
    raw = run_kernel(source, [np.ascontiguousarray(sites, dtype=np.float32), w,
                              np.array([n], dtype=np.uint32)],
                     _PART.itemsize * groups, groups, arithmetic)
    parts = np.frombuffer(raw, dtype=_PART)
    logs = [math.log(float(p["hi"]) + float(p["lo"])) for p in parts]
    return math.fsum(logs) + int(parts["exponent"].astype(np.int64).sum()) * math.log(2.0)


def weighted_log_product(sites: np.ndarray, weights: np.ndarray, arithmetic: Arithmetic) -> float:
    """Return ``sum w_p log(L_p 2^E_p)`` over site values ``(L, E)``, on the device."""
    return run_product(product_kernel_source(wgsl_source(arithmetic)),
                       normalized_sites(sites), weights, arithmetic)


def log_likelihood(tree, alignment, model, *, arithmetic: Arithmetic, p_matrices=None) -> float:
    """Return the total log-likelihood, computed on the device.

    The pruning kernel gives the site value of each pattern, and the product
    kernel multiplies the values, raised to the pattern weights, in
    float-float.  The host takes one float64 log per workgroup.
    """
    sites = site_values(tree, alignment, model, p_matrices=p_matrices)
    return weighted_log_product(sites, alignment.weights.astype(np.uint32), arithmetic)
