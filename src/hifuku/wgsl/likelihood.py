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

from hifuku.constants import (
    FF_LOW_PART_MIN,
    WGSL_EXPONENT_TRANSFER_LIMIT,
    WGSL_PRODUCT_EXPONENT_LIMIT,
    WGSL_WORKGROUP_SIZE,
    _SITE_L_FLOOR,
)
from hifuku.precision import weighted_product_log_error
from hifuku.pruning import _leaf_rows
from hifuku.wgsl.arithmetic import ARITHMETICS, Arithmetic, wgsl_source
from hifuku.wgsl.device import rounds_to_nearest, run_kernel, storage_limit, workgroup_limit

#: The precision of each quantity this engine returns, as an engine records it.
PRECISION: dict = {"logL": "float32"}

# One group product of the product kernel, as the kernel writes it.
_PART = np.dtype([("hi", "<f4"), ("lo", "<f4"), ("exponent", "<i4"), ("unused", "<i4")])
# The largest magnitude of one node's frexp exponent: a positive f32 is at
# least 2^-149, whose exponent is -148, and a largest element is below 2.
_NODE_EXPONENT = -math.frexp(float(np.finfo(np.float32).smallest_subnormal))[1]
# The largest magnitude of the exponent that the floor of the scaled site
# likelihood adds.
_FLOOR_EXPONENT = -math.frexp(_SITE_L_FLOOR)[1]
# The variant that choose_arithmetic adopted in this process.
_CHOSEN: dict = {}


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
        alignment, the transition matrices or the partials of one pattern
        do not fit the storage limit of the device, or the tree is large
        enough that an exponent could exceed what an f32 holds exactly.
    """
    rows = _leaf_rows(tree, alignment, model)
    P = transition_matrices(tree, model) if p_matrices is None else p_matrices
    codes = alignment.patterns[rows].astype(np.uint32)
    n_patterns = codes.shape[1]
    inner = tree.n_nodes - 1 - tree.n_leaves
    # Each node adds at most _NODE_EXPONENT in magnitude, and the floor of the
    # product input at most _FLOOR_EXPONENT.
    reach = _NODE_EXPONENT * (inner + 1) + _FLOOR_EXPONENT
    if reach >= WGSL_EXPONENT_TRANSFER_LIMIT:
        raise ValueError(
            f"an exponent of a {tree.n_leaves}-taxon tree could reach {reach}, "
            f"past {WGSL_EXPONENT_TRANSFER_LIMIT}, below which an f32 holds every "
            f"integer exactly.")
    per_pattern = max(inner, 1) * model.n_states * 4
    limit = storage_limit()
    pmat = np.ascontiguousarray(P, dtype=np.float32).ravel()
    if pmat.nbytes > limit:
        raise ValueError(
            f"the transition matrices of a {tree.n_leaves}-taxon tree need "
            f"{pmat.nbytes} bytes, more than the storage limit of {limit} bytes "
            f"of the device.")
    fit = limit // per_pattern
    if fit < 1:
        raise ValueError(
            f"the partials of one pattern of a {tree.n_leaves}-taxon tree need "
            f"{per_pattern} bytes, more than the storage limit of {limit} bytes "
            f"of the device.")
    chunk = min(fit, workgroup_limit() * WGSL_WORKGROUP_SIZE,
                chunk_patterns if chunk_patterns else n_patterns)
    code = _source(tree, model)
    order = _order(tree)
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

    The host takes ``log(max(L, _SITE_L_FLOOR)) + E log 2`` in float64.  As in
    the CPU engine, the floor applies to the scaled value ``L``, so it raises
    only a scaled likelihood of zero, and a site likelihood far below the
    floor keeps its value.  For a pattern of likelihood zero the two engines
    give different finite values, because their scales differ.

    Returns float64 ``(n_patterns,)``.

    Raises
    ------
    ValueError
        For the reasons of :func:`site_values`.
    """
    values = site_values(tree, alignment, model, p_matrices=p_matrices)
    scaled = np.maximum(values[:, 0].astype(np.float64), _SITE_L_FLOOR)
    return np.log(scaled) + values[:, 1].astype(np.float64) * math.log(2.0)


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
    As in :func:`pattern_log_likelihoods`, the floor ``_SITE_L_FLOOR``
    applies to the scaled value ``L``, so only a scaled likelihood of zero
    changes.
    """
    scaled = np.maximum(values[:, 0].astype(np.float64), _SITE_L_FLOOR)
    m, e = np.frexp(scaled)
    exponent = values[:, 1].astype(np.float64) + e
    return np.stack([m.astype(np.float32), exponent.astype(np.float32)], axis=1)


def host_log_product(sites: np.ndarray, weights: np.ndarray) -> float:
    """Return the host's float64 ``sum w_p log(m_p 2^E_p)`` on normalized sites."""
    # A recursive sum in this order is what the error bound counts.
    norm = normalized_sites(sites)
    log2 = math.log(2.0)
    total = 0.0
    for (m, e), w in zip(norm, weights):
        total += float(w) * (math.log(float(m)) + float(e) * log2)
    return total


def run_product(source: str, sites: np.ndarray, weights: np.ndarray,
                arithmetic: Arithmetic) -> float:
    """Run a product kernel on normalized sites, and return ``sum w_p log(site_p)``.

    Raises
    ------
    ValueError
        If a pattern's weight times its exponent, or the sum of these over
        one workgroup, could pass ``WGSL_PRODUCT_EXPONENT_LIMIT``, inside the
        range of the kernel's i32 exponents.
    """
    n = len(sites)
    w = np.ascontiguousarray(weights, dtype=np.uint32)
    limit = WGSL_PRODUCT_EXPONENT_LIMIT
    reach = (np.abs(sites[:, 1].astype(np.float64)) + 1.0) * 2.0 * np.maximum(w, 1)
    worst = int(np.argmax(reach))
    if reach[worst] >= limit:
        raise ValueError(
            f"a pattern of weight {int(w[worst])} times its exponent "
            f"{int(sites[worst, 1])} could take an exponent of the product past "
            f"{limit}, the limit inside the kernel's 32-bit integer range.")
    groups = -(-n // WGSL_WORKGROUP_SIZE)
    per_group = np.add.reduceat(reach, np.arange(0, n, WGSL_WORKGROUP_SIZE))
    if per_group.max() >= limit:
        raise ValueError(
            f"the weights times the exponents of one workgroup of "
            f"{WGSL_WORKGROUP_SIZE} patterns could take an exponent of the product "
            f"past {limit}, the limit inside the kernel's 32-bit integer range.")
    sites = np.ascontiguousarray(sites, dtype=np.float32)
    pieces = []
    # One dispatch holds at most workgroup_limit() groups.  Each slice starts
    # on a group boundary, so the groups, and the bound, do not change.
    most = workgroup_limit()
    for first in range(0, groups, most):
        count = min(most, groups - first)
        lo, hi = first * WGSL_WORKGROUP_SIZE, min(n, (first + count) * WGSL_WORKGROUP_SIZE)
        raw = run_kernel(source, [sites[lo:hi], w[lo:hi],
                                  np.array([hi - lo], dtype=np.uint32)],
                         _PART.itemsize * count, count, arithmetic)
        pieces.append(np.frombuffer(raw, dtype=_PART))
    parts = np.concatenate(pieces)
    # A recursive sum in this order is what the error bound counts.
    total = 0.0
    for part in parts:
        total += math.log(float(part["hi"]) + float(part["lo"]))
    return total + int(parts["exponent"].astype(np.int64).sum()) * math.log(2.0)


def weighted_log_product(sites: np.ndarray, weights: np.ndarray, arithmetic: Arithmetic) -> float:
    """Return ``sum w_p log(L_p 2^E_p)`` over site values ``(L, E)``, on the device."""
    return run_product(product_kernel_source(wgsl_source(arithmetic)),
                       normalized_sites(sites), weights, arithmetic)


def _random_sites(n, seed):
    """Random normalized site values ``(m, E)`` and weights, for the self-test.

    The weights mix zero, small values and values in the thousands, so the
    test covers patterns that drop out and the long powering chains of
    frequent patterns.
    """
    rng = np.random.default_rng(seed)
    m = (0.5 + 0.5 * rng.random(n)).astype(np.float32)
    exponent = rng.integers(-60, 1, n).astype(np.float32)
    weights = rng.choice([0, 1, 2, 3, 17, 250, 4999], n).astype(np.uint32)
    return np.stack([m, exponent], axis=1), weights


def _self_test_input():
    return _random_sites(1000, seed=0)


def self_test(arithmetic: Arithmetic, run=None) -> str | None:
    """Run the product kernel in ``arithmetic`` on a fixed input, and say why it fails.

    The kernel's total is compared with the host's float64 sum of the same
    site values, within :func:`hifuku.precision.weighted_product_log_error`.
    Both sides start from the same values, so the comparison measures the
    float-float arithmetic alone.  ``run(sites, weights)`` replaces the
    production kernel of ``arithmetic``.

    Returns None when the total is within the bound, and the reason when it
    is not.
    """
    sites, weights = _self_test_input()
    norm = normalized_sites(sites)
    if run is None:
        source = product_kernel_source(wgsl_source(arithmetic))

        def run(s, w):
            return run_product(source, s, w, arithmetic)

    got = run(norm, weights)
    want = host_log_product(sites, weights)
    magnitudes = np.abs(np.log(norm[:, 0].astype(np.float64))
                        + norm[:, 1].astype(np.float64) * math.log(2.0))
    bound = weighted_product_log_error(weights, magnitudes, WGSL_WORKGROUP_SIZE)
    if abs(got - want) <= bound:
        return None
    return (f"the total differs from the host sum by {abs(got - want):.3e}, "
            f"past the bound of {bound:.3e}")


def choose_arithmetic(candidates=ARITHMETICS, check=None, rounding=None) -> Arithmetic:
    """Return the first variant whose self-test passes on this device.

    ``check(arithmetic)`` returns None for a variant that passes, and
    defaults to :func:`self_test`.  ``rounding()`` says whether the device
    rounds to nearest, and defaults to
    :func:`hifuku.wgsl.device.rounds_to_nearest`.  A variant whose check
    raises, for example because the shader does not compile, is skipped.
    With the defaults, the choice is made once per process.

    Raises
    ------
    RuntimeError
        If the device does not round to nearest, which every variant
        assumes, or if no variant passes.  The message names each variant
        and the reason it failed.
    """
    default = check is None and rounding is None and candidates is ARITHMETICS
    if default and "choice" in _CHOSEN:
        return _CHOSEN["choice"]
    if not (rounding or rounds_to_nearest)():
        raise RuntimeError("the device does not round float32 addition to nearest, "
                           "and every float-float variant assumes that it does.")
    reasons = []
    for arithmetic in candidates:
        try:
            reason = (check or self_test)(arithmetic)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        if reason is None:
            if default:
                _CHOSEN["choice"] = arithmetic
            return arithmetic
        reasons.append(f"{arithmetic}: {reason}")
    raise RuntimeError("no float-float variant is exact on this device.  "
                       + "  ".join(reasons))


def log_likelihood(tree, alignment, model, *, arithmetic: Arithmetic | None = None,
                   p_matrices=None) -> float:
    """Return the total log-likelihood, computed on the device.

    The pruning kernel gives the site value of each pattern, and the product
    kernel multiplies the values, raised to the pattern weights, in
    float-float.  The host takes one float64 log per workgroup.  When
    ``arithmetic`` is None, :func:`choose_arithmetic` chooses the variant.

    Raises
    ------
    ValueError
        For the reasons of :func:`site_values`, or if a pattern weight times
        its exponent could pass the exponent range of the product kernel
        (:func:`run_product`).
    RuntimeError
        If ``arithmetic`` is None and no variant passes its self-test on the
        device (:func:`choose_arithmetic`).
    """
    arithmetic = arithmetic or choose_arithmetic()
    sites = site_values(tree, alignment, model, p_matrices=p_matrices)
    return weighted_log_product(sites, alignment.weights.astype(np.uint32), arithmetic)
