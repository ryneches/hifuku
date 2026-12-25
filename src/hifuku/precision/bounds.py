"""Bounds on the rounding error of hifuku's computations.

Each function returns a bound that follows from the precisions at which a
quantity is computed, by a derivation in ``docs/theory/algebra/`` that the
function names.  A test compares two readings of a quantity within the sum of
their bounds.
"""
from __future__ import annotations

import functools
import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from hifuku.constants import (
    ANCHOR_SNAP_MARGIN,
    ANCHOR_SNAP_MAX_SPLITS,
    FF_EXPM1_FLOOR,
    FF_EXPM1_REDUCTION_MARGIN,
    FF_EXPM1_TERMS,
    FF_LOW_PART_MIN,
    FF_RSQRT_DOMAIN,
    FF_RSQRT_NEWTON_STEPS,
    FF_TRUNCATION_TARGET,
    GAIN_FIXED_BITS,
    QUARTET_RHO,
    _N_THREADS,
)
from hifuku.precision.assumptions import HOST_EXP_DOMAIN, HOST_EXP_ERROR, HOST_HYPOT_ERROR
from hifuku.precision.formats import FLOAT32_MIN_NORMAL, FLOAT32_UNIT_ROUNDOFF, FLOAT_TYPES
from hifuku.precision.model import (
    ARITHMETIC_ERROR,
    COMPENSATED_SUM_LIMIT,
    COMPENSATED_SUM_TERM,
    FF_ADD_RELATIVE_ERROR,
    FF_MUL_RELATIVE_ERROR,
    FF_SPLIT_ERROR,
    UNIT_ROUNDOFF,
    WGSL_F32_ABSOLUTE_ERROR,
    WGSL_F32_ULP_ERROR,
)


def coarser(a, b) -> str:
    """Return the coarser of two recorded precisions.

    Raises
    ------
    ValueError
        If either precision is unrecorded, which is an empty value, or names a
        type that is not in :data:`FLOAT_TYPES`.
    """
    for kind in (a, b):
        if not kind:
            raise ValueError(
                "a precision is unrecorded, so no tolerance follows from it.  "
                "The record comes from a file written before precision was "
                "recorded, or from an engine that declares none.")
        if kind not in FLOAT_TYPES:
            raise ValueError(
                f"{kind!r} is not a precision that this package records.  It "
                f"records {', '.join(FLOAT_TYPES)}.")
    return FLOAT_TYPES[min(FLOAT_TYPES.index(a), FLOAT_TYPES.index(b))]


def z_squared_tolerance(tree, triangle, taxon_table, first: str,
                        second: str) -> tuple[float, float]:
    """Return a float64 reading of ``z^2`` for ``tree``, and a bound on how far
    two readings made at the precisions ``first`` and ``second`` can differ.

    A float32 reading is the device engine's.  It adds each run of merged edges
    in float32 and reads the anchors' split lengths rounded to float32.  A
    float64 reading is the host engine's.  It works in float64 and forms its
    sums with Python's compensated ``sum``.  Both engines then place the tree
    with the closed form in :func:`hifuku.anchor_triangle.barycentric_from_squared`.
    A float-float reading is the WGSL engine's.  It adds the runs and reads
    the anchors as the CUDA engine does, and forms the sums, the cosine and the
    closed form in float-float.

    The bound is the sum of the two readings' distances from the exact value, so
    it also bounds the distance of either reading from the returned one.  Each
    step follows the derivation in
    ``docs/theory/algebra/higham2002accuracy-kuhner1994-residual-rounding.py``.
    Such a bound usually exceeds the actual difference by orders of magnitude,
    so a test on it detects a disagreement that rounding cannot explain.

    Parameters
    ----------
    tree : HifukuTree
        The tree both readings are of.
    triangle : AnchorTriangle
        The chart, with its anchors and its metric weight.
    taxon_table : TaxonTable
        The namespace the tree and the anchors are read in.
    first, second : str
        The recorded precisions of the two readings.

    Returns
    -------
    (z2, bound) : (float, float)

    Raises
    ------
    ValueError
        If a precision is unrecorded or unknown, if the tree cannot be measured
        against an anchor, or if a sum is too long for the compensated-sum bound.

    Ref: higham2002accuracy, kuhner1994branch, robinson1981rf.
    """
    from hifuku.anchor_triangle import barycentric_from_squared
    from hifuku.archive import _set_global_leaf_indices

    from hifuku.metric.branch_score import require_branch_score_metric
    require_branch_score_metric(triangle.tree_metric, "the precision check")
    coarser(first, second)
    _set_global_leaf_indices(tree, taxon_table)
    anchors = (triangle.r1, triangle.r2, triangle.r3)
    for anchor in anchors:
        _set_global_leaf_indices(anchor, taxon_table)
    w = float(triangle.tree_metric.w)
    readings = [anchor_reading(tree, anchor, w) for anchor in anchors]

    errors = {kind: [_squared_distance_error(r, kind) for r in readings]
              for kind in FLOAT_TYPES}
    _lambdas, z = barycentric_from_squared(
        *(r["s2"] for r in readings), triangle)
    bound = sum(_residual_squared_error(readings, triangle, errors[kind],
                                        errors["float64"], kind)
                for kind in (first, second))
    return z * z, bound


def gamma_bound(k: int, unit: float) -> float:
    """Return ``gamma_k = k u / (1 - k u)``, the relative bound of k roundings.

    A product of k factors ``(1 + delta_i)^(+-1)`` with each
    ``|delta_i| <= u`` is ``1 + theta`` with ``|theta| <= gamma_k``.  A
    recursive sum of k + 1 terms therefore errs by at most ``gamma_k`` times
    the sum of their absolute values.  A count below zero counts as zero.

    Parameters
    ----------
    k : int
        The number of roundings.
    unit : float
        The unit roundoff u.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``k u`` reaches 1, where the bound does not hold.

    Ref: higham2002accuracy (Lemma 3.1).
    """
    k = max(k, 0)
    if k * unit >= 1.0:
        raise ValueError(
            f"a sum of {k} terms at unit roundoff {unit} has no rounding "
            f"bound of this form, because k u reaches 1.")
    return k * unit / (1.0 - k * unit)


def sum_difference_error(roundings: int, first: str = "float32",
                         second: str = "float64") -> float:
    """Return the relative bound on the difference of one recursive sum of
    nonnegative terms at two precisions.

    Each sum is within ``gamma_(roundings)`` of the exact sum at its own unit
    roundoff, relative to the exact sum.  The two sums therefore differ by at
    most ``gamma_(roundings)(u_first) + gamma_(roundings)(u_second)`` times
    the exact sum.  A quartet column, which is a sum of the edge lengths of a
    path, differs between a device and the host by at most this bound.

    Parameters
    ----------
    roundings : int
        The number of roundings of each sum, one fewer than the number of
        terms.
    first, second : str
        The two precisions, keys of ``UNIT_ROUNDOFF``.

    Returns
    -------
    float

    Ref: higham2002accuracy (Lemma 3.1).
    """
    return (gamma_bound(roundings, UNIT_ROUNDOFF[first])
            + gamma_bound(roundings, UNIT_ROUNDOFF[second]))


def pruning_log_error(n_leaves: int, n_states: int, kind: str, magnitude: float) -> float:
    """Return a bound on the error of one engine's site log-likelihood.

    The bound is on the distance between the computed value and the exact
    value for the same float32 transition matrices and tip partials and the
    model's float64 state frequencies.  The partial likelihoods are at
    precision ``kind``.  Every term of the pruning recursion is nonnegative,
    so the relative error of the site likelihood is at most ``gamma_K``, with
    ``K = N (2S + 3) + S + 1`` for ``N = n_leaves - 1`` internal nodes and
    ``S = n_states`` states.  The count covers the rescaling of each of
    Hifuku's engines: a power of two (WGSL, the CUDA survey walk and the
    stand-alone CUDA likelihood kernels of :mod:`hifuku.gpu_pruning`) or a
    division (CPU), and frequencies held in float32.  The logs and the
    log-scale sums are float64.  ``magnitude`` is a bound on the absolute
    value of the computed site log-likelihood.

    The bound assumes rounding to nearest, no subnormal partial element, and
    a host log within one unit in the last place.

    Derived in
    docs/theory/algebra/higham2002accuracy-felsenstein1981-pruning-rounding.py.
    Ref: higham2002accuracy (Lemmas 3.1 and 3.3).

    Raises
    ------
    ValueError
        If ``K u`` reaches 1, where the bound has no meaning.
    """
    internal = n_leaves - 1
    count = internal * (2 * n_states + 3) + n_states + 1
    g = gamma_bound(count, UNIT_ROUNDOFF[kind])
    if g >= 1.0:
        raise ValueError(
            f"a pruning of {n_leaves} taxa and {n_states} states has no rounding "
            f"bound at {kind}, because k u reaches 1.")
    # The float64 terms of an engine have absolute values that sum to at most
    # 3 |l| + 2 N log 2 + 1: the WGSL exponent term can be positive.
    spread = 3.0 * magnitude + 2.0 * internal * math.log(2.0) + 1.0
    return -math.log1p(-g) + gamma_bound(internal + 2, UNIT_ROUNDOFF["float64"]) * spread


def weighted_product_log_error(weights, magnitudes, workgroup: int) -> float:
    """Return a bound on the error of the WGSL product total.

    The bound is on the distance between the device total and the host's
    float64 sum of ``w_p l_p`` for the same site values, where
    ``magnitudes[p] = |l_p|``.  The WGSL product kernel raises each
    normalized site value to its weight and multiplies the powers of one
    workgroup in float-float.  The product of a group carries at most
    ``sum w_p + workgroup - 1`` factors of the error of one product.  The
    host part counts every rounding of the two recursive float64 sums that
    :func:`hifuku.wgsl.likelihood.host_log_product` and
    :func:`hifuku.wgsl.likelihood.run_product` perform.

    Derived in
    docs/theory/algebra/joldes2017tight-higham2002accuracy-weighted-product.py.
    Ref: muller2022formalization (Theorems 2.7 and 2.8);
    higham2002accuracy (Lemma 3.1; eq. (3.5)).
    """
    weights = np.asarray(weights, dtype=np.float64)
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    per_product = math.expm1(math.log1p(FF_MUL_RELATIVE_ERROR)
                             + math.log1p(2.0 * FF_LOW_PART_MIN))
    groups = max(1, -(-len(weights) // workgroup))
    device = 0.0
    for g in range(groups):
        count = float(weights[g * workgroup:(g + 1) * workgroup].sum()) + workgroup - 1
        delta = math.expm1(count * math.log1p(per_product))
        device += -math.log1p(-delta)
    # Both host sums are recursive, with every rounding counted: the
    # reference terms, and the group logs with the exponent term.
    v = UNIT_ROUNDOFF["float64"]
    weighted = float(np.dot(weights, magnitudes))
    host = (gamma_bound(len(weights) + 3, v) * (weighted + 2.0 * math.log(2.0) * weights.sum())
            + gamma_bound(groups + 3, v) * (weighted + 2.0 * groups))
    return device + host


def engine_total_difference_error(n_leaves: int, n_states: int, kind: str, weights,
                                  pattern_logs, workgroup: int) -> float:
    """Return a bound on the difference of the WGSL total log-likelihood and the
    total of the CPU or CUDA engine, for the same tree, model and alignment.

    The bound is the sum of three parts:

    1. Each engine's site log-likelihood ``l_p`` is within
       :func:`pruning_log_error` of the exact value at precision ``kind``.  The
       two engines therefore differ by twice that bound at each pattern, and
       the totals by the weighted sum of these differences.
    2. The WGSL engine forms its total as a weighted product, within
       :func:`weighted_product_log_error` of the float64 sum of ``w_p l_p``.
    3. The other engine forms the float64 sum of ``w_p l_p`` recursively,
       within ``gamma_(P+1)(u64) sum w_p |l_p|`` for P patterns.

    Parameters
    ----------
    n_leaves, n_states : int
        The taxa of the tree and the states of the model.
    kind : str
        The coarser precision of the partial likelihoods of the two engines.
    weights : array_like
        The pattern weights ``w_p``, nonnegative integers.
    pattern_logs : array_like
        The site log-likelihoods ``l_p`` of one engine.
    workgroup : int
        The workgroup size of the WGSL product kernel.

    Returns
    -------
    float

    Ref: higham2002accuracy (Lemma 3.1).
    """
    weights = np.asarray(weights)
    magnitudes = np.abs(np.asarray(pattern_logs, dtype=np.float64))
    per = [2 * pruning_log_error(n_leaves, n_states, kind, abs(x)) for x in pattern_logs]
    real = weights.astype(np.float64)
    return (float(np.dot(real, per))
            + weighted_product_log_error(weights.astype(np.uint32), magnitudes, workgroup)
            + gamma_bound(len(magnitudes) + 1, UNIT_ROUNDOFF["float64"])
            * float(np.dot(real, magnitudes)))


def ff_expm1_error() -> tuple:
    """Return ``(relative, absolute)`` bounds of the WGSL float-float expm1.

    For a float-float ``x`` with ``FF_EXPM1_FLOOR < x <= 1/2``, the computed
    value lies within ``relative * |expm1(x)| + absolute`` of ``expm1(x)``.
    The relative bound is set by the reduction ``r = x - k ln 2``, whose error
    grows with ``|k|``; the absolute term covers a device that flushes
    subnormal values.

    Derived in
    docs/theory/algebra/joldes2017tight-higham2002accuracy-expm1.py.
    Ref: joldes2017tight; muller2022formalization (Theorems 2.7 and 2.8).
    """
    em, ea, dc = FF_MUL_RELATIVE_ERROR, FF_ADD_RELATIVE_ERROR, FF_SPLIT_ERROR
    ln2 = math.log(2.0)
    k_max = math.floor(abs(FF_EXPM1_FLOOR) / ln2 + 0.5)
    # k is rounded from a float32 product, so |r| can pass ln 2 / 2 a little.
    r_max = ln2 / 2.0 + abs(FF_EXPM1_FLOOR) * gamma_bound(3, UNIT_ROUNDOFF["float32"])

    def delta_r(k):
        return abs(k) * ln2 * (dc + em + dc * em) * (1.0 + ea) + ea * r_max

    # The derivation fixes the Taylor degree for |r| up to r_max + margin.
    if delta_r(k_max) > FF_EXPM1_REDUCTION_MARGIN:
        raise AssertionError("the reduction error exceeds the margin the Taylor "
                             "degree was derived for")
    r_bound = r_max + FF_EXPM1_REDUCTION_MARGIN
    rho_e = dc / 2.0 + 1.5 * ea + 2.0 * em + FF_TRUNCATION_TARGET
    # k <= -1: the scale 2^k shrinks the reduction error faster than |k| grows it.
    lower = 1.0 - math.exp(r_bound) / 2.0
    e_max = (math.exp(r_bound) - 1.0) / 2.0
    rho_neg = (e_max * rho_e + math.exp(r_bound) / 2.0 * delta_r(1)) / lower + ea
    # k = 1: r lies in [-r_bound, 1/2 - ln 2] and the result is 2 e^r - 1.
    lower_1 = 2.0 * math.exp(-r_bound) - 1.0
    rho_pos = (2.0 * (1.0 - math.exp(-r_bound)) * rho_e + 2.0 * delta_r(1)) / lower_1 + ea
    saturation = math.exp(FF_EXPM1_FLOOR) / (1.0 - math.exp(FF_EXPM1_FLOOR))
    absolute = 2.0 * (3 * FF_EXPM1_TERMS + 6) * FLOAT32_MIN_NORMAL
    return max(rho_e, rho_neg, rho_pos, saturation), absolute


def ff_rsqrt_start_error() -> float:
    """Return a relative bound on the start of :func:`ff_rsqrt_error`'s iteration.

    The start is WGSL's ``inverseSqrt`` of the high part of the scaled
    argument ``m`` in [1/2, 2).  ``inverseSqrt`` is within 2 ULP.  One ULP is
    at most ``2u`` on (1/sqrt(2), sqrt(2)], so the relative error of the start
    is at most ``2 * 2u * sqrt(2)``.  The low part of ``m``, which the start
    ignores, moves the result by a relative ``u (1 + 4u)`` at most.

    Returns
    -------
    float
        ``(1 + 4u sqrt(2)) (1 + u (1 + 4u)) - 1`` for the float32 unit
        roundoff u.

    Derived in docs/theory/algebra/w3c2026wgsl-joldes2017tight-ff-rsqrt.py,
    item 2.  Ref: w3c2026wgsl (section 15.7.4.1, inverseSqrt).
    """
    u = FLOAT32_UNIT_ROUNDOFF
    ulp = 2 * u
    start = WGSL_F32_ULP_ERROR["inverseSqrt"] * ulp * math.sqrt(2.0)
    return (1.0 + start) * (1.0 + u * (1.0 + 4 * u)) - 1.0


def ff_rsqrt_error() -> float:
    """Return a relative bound on the WGSL float-float reciprocal square root.

    For a float-float ``x`` in ``FF_RSQRT_DOMAIN``, [2^-60, 2^100], the computed value lies within
    ``ff_rsqrt_error() / sqrt(x)`` of ``1 / sqrt(x)``.  The start is WGSL's
    ``inverseSqrt``, with an error of at most 2 ULP, and each of
    ``FF_RSQRT_NEWTON_STEPS`` Newton steps squares the relative error and adds
    the rounding of its float-float operations.  A device that flushes a
    subnormal low part of ``x`` or of the result adds a fixed term.

    Derived in docs/theory/algebra/w3c2026wgsl-joldes2017tight-ff-rsqrt.py.
    Ref: w3c2026wgsl (section 15.7.4.1, inverseSqrt); joldes2017tight;
    muller2022formalization.
    """
    em, ea = FF_MUL_RELATIVE_ERROR, FF_ADD_RELATIVE_ERROR
    rho_q = (1.0 + em) ** 2 - 1.0
    e = ff_rsqrt_start_error()
    for _ in range(FF_RSQRT_NEWTON_STEPS):
        d = 2.0 * e + e * e + rho_q * (1.0 + e) ** 2 * (1.0 + ea)
        rounding = ((1.0 + e) / 2.0 * (rho_q * (1.0 + e) ** 2 + ea * d)
                    + em * (1.0 + e) * d + ea * (1.0 + e) * (1.0 + d))
        e = 1.5 * e * e + 0.5 * e ** 3 + rounding
    # A flushed low part of x, relative to the smallest x of the domain, and of
    # the result, relative to the smallest result.
    low, high = FF_RSQRT_DOMAIN
    t = FLOAT32_MIN_NORMAL / low
    flush = t * (1.0 + t) / 2.0 + FLOAT32_MIN_NORMAL * math.sqrt(2.0 * high)
    return e + flush


@functools.lru_cache(maxsize=None)
def anchor_snap() -> tuple:
    """``(c0, c1)``: the length term ``1 - cos`` of a walker whose topology
    matches an anchor's reads as zero when it is at most ``c0 + c1 n``, ``n``
    the split count.

    ``c0 + c1 n`` bounds the computed ``1 - cos`` of a walker that is the
    anchor, on every engine, for ``n`` up to ``ANCHOR_SNAP_MAX_SPLITS``:
    ``c0 = 8 u32^2 + 2 rho + 2 u_f + s / 2`` and
    ``c1 = (3/2) u_f / (1 - N u_f) + (1/2) v / (1 - N v)``, with rho the bound
    of the float-float reciprocal square root, u_f the float-float unit
    roundoff, v the float64 one and s the error of splitting a float64 value
    into float-float.  Both are multiplied by ``ANCHOR_SNAP_MARGIN``.

    Derived in docs/theory/algebra/kuhner1994branch-joldes2017tight-anchor-snap.py.
    Ref: kuhner1994branch; higham2002accuracy (Lemma 3.1); joldes2017tight.
    """
    u32 = UNIT_ROUNDOFF["float32"]
    uf = UNIT_ROUNDOFF["float-float"]
    v = UNIT_ROUNDOFF["float64"]
    big = ANCHOR_SNAP_MAX_SPLITS
    c0 = 8.0 * u32 * u32 + 2.0 * ff_rsqrt_error() + 2.0 * uf + FF_SPLIT_ERROR / 2.0
    c1 = 1.5 * uf / (1.0 - big * uf) + 0.5 * v / (1.0 - big * v)
    return ANCHOR_SNAP_MARGIN * c0, ANCHOR_SNAP_MARGIN * c1


def snapped_cosine(cosine: float, rf: float, n_splits: int) -> float:
    """``cosine`` clamped at one, and one when ``rf`` is zero and ``1 - cosine``
    is within :func:`anchor_snap` of zero for ``n_splits`` splits."""
    if cosine > 1.0:
        return 1.0
    c0, c1 = anchor_snap()
    if rf == 0.0 and 1.0 - cosine <= c0 + c1 * n_splits:
        return 1.0
    return cosine


def normal_draw_error(u1, z_wgsl, z_cuda) -> np.ndarray:
    """Return a bound on the distance between the two walks' normal draws.

    For float32 uniforms ``u1`` (and any ``u2``), the WGSL walk's float32
    Box-Muller draw ``z_wgsl`` and the CUDA walk's ``z_cuda`` differ by at
    most the returned value.  The bound reads the two draws only for the
    rounding of their final products.  Arrays broadcast.

    Derived in docs/theory/algebra/w3c2026wgsl-higham2002accuracy-walk-draws.py.
    Ref: w3c2026wgsl (section 15.7.4.1); higham2002accuracy (Theorem 2.2).
    """
    from hifuku.constants import _BOX_MULLER_U_FLOOR
    u = UNIT_ROUNDOFF["float32"]
    v = UNIT_ROUNDOFF["float64"]
    floor = np.float64(np.float32(_BOX_MULLER_U_FLOOR))
    u1 = np.maximum(np.asarray(u1, dtype=np.float64), floor)
    log_u1 = np.log(u1)
    q = -2.0 * log_u1
    r_c = np.sqrt(q)
    a_l, r_l = ARITHMETIC_ERROR["float32"]["log"]
    d_log = np.where(u1 >= 0.5, a_l, r_l * np.abs(log_u1))
    d_q = 2.0 * d_log + 2.0 * v * q
    # sqrt as 1 / inverseSqrt.
    sqrt_rel = ARITHMETIC_ERROR["float32"]["sqrt"]
    r_w = np.sqrt(q + d_q)
    with np.errstate(divide="ignore", invalid="ignore"):
        lipschitz = np.where(r_c > 0, d_q / r_c, np.inf)
    d_r = np.minimum(lipschitz, np.sqrt(d_q)) + sqrt_rel * r_w + (u + v) * r_c
    # The angle: WGSL's cos on [-pi, pi], the float32 angle, and pi rounded to
    # float32, within one unit of pi, 4u (item 1).
    d_c = (WGSL_F32_ABSOLUTE_ERROR["cos"] + math.pi * (2 * u + u * u) + 4 * u + u
           + (4 * math.pi + 3) * v)
    return ((1.0 + d_c) * d_r + r_c * d_c
            + u * (np.abs(np.asarray(z_wgsl, np.float64)) + np.abs(np.asarray(z_cuda, np.float64))))


def scale_squarings(scale_width: float) -> int:
    """The smallest ``J >= 0`` with ``2^J >= scale_width``.

    The WGSL walk forms the scale factor exp((u - 1/2) w) as
    exp((u - 1/2) w 2^-J) squared ``J`` times, so that the argument lies in
    [-1/2, 1/2], inside the domain of its float-float expm1.
    """
    return max(0, math.ceil(math.log2(scale_width))) if scale_width > 1.0 else 0


def scale_factor_band(u: float, w: float) -> float:
    """Return how close to a float32 rounding boundary the two walks' scale
    factors must lie to round apart.

    For a float32 uniform ``u`` and a nonnegative scale width ``w``, the
    CUDA walk's float64 ``exp((u - 1/2) w)`` and the WGSL walk's float-float
    value both lie within the returned distance of the exact factor, so their
    float32 roundings agree unless a rounding boundary lies that close to it.

    Derived in docs/theory/algebra/w3c2026wgsl-higham2002accuracy-walk-draws.py.
    Ref: higham2002accuracy (Theorem 2.2); joldes2017tight.
    """
    v = UNIT_ROUNDOFF["float64"]
    U = (float(u) - 0.5) * float(w)
    c = math.exp(U)
    relative, absolute = ff_expm1_error()
    cuda = 3.0 * v * c + abs(U) * v * c
    # The base exp(U 2^-J), then J squarings (2^J - 1 product roundings).
    J = scale_squarings(float(w))
    x = math.ldexp(U, -J)
    b = math.exp(x)
    r_b = ((relative * abs(b - 1.0) + absolute
            + (FF_SPLIT_ERROR + FF_MUL_RELATIVE_ERROR) * abs(x) * b) / b
           + FF_ADD_RELATIVE_ERROR)
    power = 2 ** J
    wgsl = math.expm1(power * math.log1p(r_b)
                      + (power - 1) * math.log1p(FF_MUL_RELATIVE_ERROR)) * c
    return cuda + wgsl


def gain_is_exact(new_fitness, old_fitness):
    """True where the fixed-point gain of an improvement equals the float64 gain.

    The two fitnesses are float32.  Where both have magnitude at least 8 and
    they differ by less than ``2^32``, the difference is a whole number of
    units of ``2^-GAIN_FIXED_BITS``, and the CUDA pool's float64 gain and the
    WGSL pool's fixed-point gain are the same number.  A float64 sum of such
    gains is exact in any order while the sum of their magnitudes stays below
    ``2^33``, so the two pools' gain counters agree to the bit.

    Derived in docs/theory/algebra/higham2002accuracy-fixed-point-gain.py.
    Ref: higham2002accuracy (equation 2.1).
    """
    # A float32 of magnitude 2^(24 - 1 - B) or more is a whole number of
    # units 2^-B, and float64 rounds x + 1/2 exactly below 2^52 units.
    floor = 2.0 ** (24 - 1 - GAIN_FIXED_BITS)
    limit = 2.0 ** (52 - GAIN_FIXED_BITS)
    a = np.asarray(new_fitness, dtype=np.float32).astype(np.float64)
    b = np.asarray(old_fitness, dtype=np.float32).astype(np.float64)
    return ((np.abs(a) >= floor) & (np.abs(b) >= floor)
            & (np.abs(a - b) < limit))


def gain_error(n_improvements: int, magnitude: float) -> float:
    """Bound the difference between the float64 gain counter and the
    fixed-point one.

    ``n_improvements`` is the number of improvements summed, and
    ``magnitude`` is the sum of their absolute gains.  Each fixed-point gain
    below ``2^43`` log-likelihood is within one unit, ``2^-GAIN_FIXED_BITS``,
    of its exact value, and the float64 counter is a sum of ``n`` rounded
    terms in some order.  Both counters start at zero.  Where
    :func:`gain_is_exact` holds for every improvement and ``magnitude`` is
    below ``2^33``, the two counters are equal and this bound is not needed.

    Derived in docs/theory/algebra/higham2002accuracy-fixed-point-gain.py.
    Ref: higham2002accuracy (Lemma 3.1, section 4.2).
    """
    return (n_improvements * 2.0 ** -GAIN_FIXED_BITS
            + gamma_bound(n_improvements, UNIT_ROUNDOFF["float64"]) * magnitude)


def transition_matrix_error(terms: float, kind: str, n_states: int,
                            coefficients: float = 0.0) -> float:
    """Return a bound on the error of one transition matrix entry before rounding.

    ``kind`` is ``"float-float"`` for the WGSL engine's expm1 form, with
    ``terms = R_ij sum_l |U_il U_jl expm1(lambda_l t)|`` and
    ``coefficients = R_ij sum_l |U_il U_jl|``, where
    ``R_ij = sqrt(pi_j / pi_i)``.  It is ``"float64"`` for the CUDA engine's
    exp form, with ``terms = R_ij sum_l |U_il U_jl exp(lambda_l t)|`` and the
    same ``coefficients``, which carry the rounding of ``lambda_l t``.  The
    exact value is the one for the float64 eigensystem.

    Derived in
    docs/theory/algebra/joldes2017tight-higham2002accuracy-expm1.py, items 8
    and 9.  Ref: higham2002accuracy (Lemma 3.1; eq. (3.5)).

    Raises
    ------
    ValueError
        If ``kind`` is neither ``"float-float"`` nor ``"float64"``.
    """
    if kind == "float64":
        v = UNIT_ROUNDOFF["float64"]
        g = gamma_bound(n_states + 5, v)
        # The rounding of lambda t, at most |x| e^x v <= v / e for each term.
        return g * terms + coefficients * v * (1.0 + 2.0 * v) * (1.0 + g) / math.e
    if kind != "float-float":
        raise ValueError(f"{kind!r} is not a kind this bound covers; it covers "
                         f"'float-float' and 'float64', and not float32.")
    em, ea, dc = FF_MUL_RELATIVE_ERROR, FF_ADD_RELATIVE_ERROR, FF_SPLIT_ERROR
    relative, absolute = ff_expm1_error()
    return (terms * (relative + 4.0 * dc + 4.0 * em + (n_states - 1) * ea)
            + coefficients * absolute + ea * (1.0 + terms)
            + (3 * n_states + 3) * FLOAT32_MIN_NORMAL)


def _sqrt_up(value: Fraction) -> float:
    """The smallest binary64 number whose square is at least ``value``, or one
    near it from above: an upper bound on the square root of a nonnegative
    rational."""
    if value <= 0:
        return 0.0
    x = math.sqrt(float(value))
    while Fraction(x) ** 2 < value:
        x = math.nextafter(x, math.inf)
    return x


def _frobenius_up(rows) -> float:
    """An upper bound on the Frobenius norm of a matrix of rationals."""
    return _sqrt_up(sum((v * v for row in rows for v in row), Fraction(0)))


@functools.lru_cache(maxsize=64)
def _eigensystem_parts(n: int, s_bytes: bytes, u_bytes: bytes, lam_bytes: bytes) -> tuple:
    """``(tau, phi, s, l, lambda_plus)`` of a computed eigensystem, evaluated
    exactly in rational arithmetic from its binary64 values; see
    :func:`model_transition_error`."""
    S = np.frombuffer(s_bytes, dtype=np.float64).reshape(n, n)
    U = np.frombuffer(u_bytes, dtype=np.float64).reshape(n, n)
    lam = np.frombuffer(lam_bytes, dtype=np.float64)
    Sq = [[Fraction(float(x)) for x in row] for row in S]
    Uq = [[Fraction(float(x)) for x in row] for row in U]
    lq = [Fraction(float(x)) for x in lam]
    gram = [[sum((Uq[k][i] * Uq[k][j] for k in range(n)), Fraction(0)) - (i == j)
             for j in range(n)] for i in range(n)]
    resid = [[sum((Sq[i][k] * Uq[k][j] for k in range(n)), Fraction(0)) - Uq[i][j] * lq[j]
              for j in range(n)] for i in range(n)]
    tau = _frobenius_up(gram)
    phi = _frobenius_up(resid)
    s = _frobenius_up(Sq)
    return tau, phi, s, float(np.max(np.abs(lam))), max(0.0, float(np.max(lam)))


def model_transition_error(model, t: float, form: str = "exp") -> np.ndarray:
    """Return a bound on the distance between each transition matrix entry that
    the model's computed eigensystem gives and the entry of exp(Qt) for the
    model as given, ``(S, S)``.

    The model as given is the exact real model of its exchangeabilities and
    frequencies.  The computed value is the entry of the exp form
    ``R~_ij (U~ exp(Lambda~ t) U~^T)_ij`` (``form="exp"``) or the expm1 form
    ``delta_ij + R~_ij (U~ expm1(Lambda~ t) U~^T)_ij`` (``form="expm1"``),
    evaluated exactly, with ``R~_ij = inv_sqrt_pi_i sqrt_pi_j``.  The rounding
    of an engine's evaluation adds :func:`transition_matrix_error`.

    The bound is ``R_ij ((1 + rho) B + rho)``, with ``B + tau`` in place of
    ``B`` and ``delta_ij rho`` added for the expm1 form, where
    ``B = tau (1 + sqrt(1 + tau)) exp(lambda_+ t) + t eta exp(eta t)`` and
    ``eta = phi + sigma + tau (s + l)``.  Here ``tau`` bounds the departure of
    ``U~^T U~`` from the identity, ``phi`` the residual ``S~ U~ - U~ Lambda~``,
    ``s`` the norm of ``S~``, ``l`` the largest eigenvalue modulus,
    ``lambda_+`` the largest eigenvalue or zero, ``sigma`` the rounding of S~
    and ``rho`` that of R~.  ``tau``, ``phi`` and ``s`` are Frobenius norms,
    which bound the 2-norms, evaluated exactly in rational arithmetic from the
    binary64 values and rounded up.  ``R_ij`` is bounded by
    ``R~_ij / (1 - rho)``.

    Derived in
    docs/theory/algebra/golub2013matrix-vanloan1977sensitivity-transition-matrix.py
    and docs/theory/algebra/higham2002accuracy-tavare1986gtr-model-construction.py.
    Ref: golub2013matrix (eqs. (8.1.5)-(8.1.7)); vanloan1977sensitivity
    (eq. (3.5)); higham2002accuracy (Lemma 3.1).

    Raises
    ------
    ValueError
        If ``t`` is negative, if ``form`` is neither ``"exp"`` nor ``"expm1"``,
        or if the eigenvectors depart from orthogonality by 1 or more, where
        the bound has no meaning.
    """
    if t < 0.0:
        raise ValueError(f"a branch length of {t} is negative")
    if form not in ("exp", "expm1"):
        raise ValueError(f"{form!r} is not a form this bound covers; it covers "
                         f"'exp' and 'expm1'")
    n = int(model.n_states)
    S = np.ascontiguousarray(model.S, dtype=np.float64)
    U = np.ascontiguousarray(model.U, dtype=np.float64)
    lam = np.ascontiguousarray(model.eigvals, dtype=np.float64)
    tau, phi, s, l, lam_plus = _eigensystem_parts(n, S.tobytes(), U.tobytes(), lam.tobytes())
    if tau >= 1.0:
        raise ValueError(f"the eigenvectors depart from orthogonality by {tau}, and "
                         f"the bound needs less than 1")
    u = UNIT_ROUNDOFF["float64"]
    g = gamma_bound(6 * n + 4, u)
    sigma = g / (1.0 - g) * s
    rho = gamma_bound(6, u)
    eta = phi + sigma + tau * (s + l)
    B = tau * (1.0 + math.sqrt(1.0 + tau)) * math.exp(lam_plus * t) + t * eta * math.exp(eta * t)
    R = np.outer(model.inv_sqrt_pi, model.sqrt_pi) / (1.0 - rho)
    if form == "exp":
        return R * ((1.0 + rho) * B + rho)
    return R * ((1.0 + rho) * (B + tau) + rho) + rho * np.eye(n)


def form_difference(model) -> np.ndarray:
    """Return a bound on the distance between the exp and expm1 forms, ``(S, S)``.

    For one float64 eigensystem, the exp form
    ``R_ij sum_l U_il U_jl exp(lambda_l t)`` and the expm1 form
    ``delta_ij + R_ij sum_l U_il U_jl expm1(lambda_l t)`` differ by
    ``R_ij (U U^T)_ij - delta_ij`` at every ``t``.  This is zero for an
    orthonormal ``U``, and the float64 ``U`` of an eigensolver is orthonormal
    only to its rounding.  The bound is the float64 value of that difference
    and its rounding error.

    Derived in
    docs/theory/algebra/joldes2017tight-higham2002accuracy-expm1.py, items 10
    and 11.  Ref: higham2002accuracy (Lemma 3.1; eq. (3.5)).
    """
    R = model.inv_sqrt_pi[:, None] * model.sqrt_pi[None, :]
    eye = np.eye(model.n_states)
    omega = R * (model.U @ model.U.T) - eye
    C = R * (np.abs(model.U) @ np.abs(model.U).T)
    return np.abs(omega) + gamma_bound(model.n_states + 3, UNIT_ROUNDOFF["float64"]) * (C + eye)


def walker_product_log_error(weights, workgroup: int) -> float:
    """Return a bound, in log, on the error of one walker's device product.

    One workgroup multiplies the weighted site values of all of a walker's
    patterns: each invocation keeps a running product over its patterns, and
    the workgroup reduces the ``workgroup`` running products by a tree.  The
    product carries at most ``sum w_p + workgroup - 1`` factors of the error
    of one float-float product.

    Derived in
    docs/theory/algebra/joldes2017tight-higham2002accuracy-walker-fitness.py,
    item 1.  Ref: muller2022formalization (Theorems 2.7 and 2.8);
    knuth1997seminumerical (section 4.6.3, Algorithm A).
    """
    per_product = math.expm1(math.log1p(FF_MUL_RELATIVE_ERROR)
                             + math.log1p(2.0 * FF_LOW_PART_MIN))
    count = float(np.sum(weights)) + workgroup - 1
    return -math.log1p(-math.expm1(count * math.log1p(per_product)))


def fitness_log_error(magnitude: float) -> float:
    """Return a bound on the error of ``log(m) + E ln 2`` before its rounding.

    The device forms a walker's fitness from its product ``m 2^E``, ``m`` in
    [1/2, 1), as WGSL's float32 ``log`` of the high part of ``m`` plus
    ``E ln 2`` in float-float.  ``magnitude`` is a bound on the magnitude of
    the log-likelihood, so that ``|E| ln 2 <= magnitude + ln 2``.

    Derived in
    docs/theory/algebra/joldes2017tight-higham2002accuracy-walker-fitness.py,
    items 2 and 3.  Ref: w3c2026wgsl (section 15.7.4.1, log);
    joldes2017tight; muller2022formalization.
    """
    exponent_term = magnitude + math.log(2.0)
    # The float32 log of the high part h in [1/2, 1) errs by the absolute a_l
    # at most.  The low part l, |l| <= ulp(h) / 2 = u / 2, moves log h by less
    # than 2u (item 2).
    log_error = ARITHMETIC_ERROR["float32"]["log"][0] + 2 * FLOAT32_UNIT_ROUNDOFF
    # E ln 2 is formed from E_hi, a multiple of 2^12, and E_lo < 2^12.
    return (log_error
            + (FF_MUL_RELATIVE_ERROR + FF_SPLIT_ERROR) * (exponent_term + 2.0 ** 13 * math.log(2.0))
            + FF_ADD_RELATIVE_ERROR * exponent_term
            + FF_ADD_RELATIVE_ERROR * (exponent_term + 1.0))


def walker_fitness_error(n_leaves: int, n_states: int, kind: str, weights, magnitudes,
                         workgroup: int, matrix_shift: float,
                         cuda_threads: int = _N_THREADS) -> float:
    """Return the distance allowed between a walker's WGSL and CUDA fitness.

    Both are float32 values for the same tree.  ``kind`` is the precision of
    the partials that bounds both engines' pruning (the coarser of the two),
    ``magnitudes[p]`` bounds the magnitude of pattern ``p``'s log-likelihood,
    and ``matrix_shift`` bounds the log shift that the difference of the two
    engines' transition matrices causes in the total.  The CUDA engine adds
    its weighted pattern terms in a chain per thread and then by a tree of
    ``cuda_threads`` sums.

    Derived in
    docs/theory/algebra/joldes2017tight-higham2002accuracy-walker-fitness.py.
    Ref: higham2002accuracy (Lemma 3.1; eq. (3.5)); w3c2026wgsl
    (section 15.7.4.1).
    """
    weights = np.asarray(weights, dtype=np.float64)
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    total = float(np.dot(weights, magnitudes))
    pruning = 2.0 * sum(w * pruning_log_error(n_leaves, n_states, kind, m)
                        for w, m in zip(weights, magnitudes))
    count = 1 + math.ceil(len(weights) / cuda_threads) + math.ceil(math.log2(cuda_threads))
    cuda_sum = gamma_bound(count, UNIT_ROUNDOFF["float64"]) * total
    bound = (pruning + matrix_shift + walker_product_log_error(weights, workgroup)
             + fitness_log_error(total) + cuda_sum)
    # Half a float32 unit of each fitness.
    return bound + float(np.spacing(np.float32(total + bound)))


def barycentric_arithmetic_error(squared, triangle,
                                 kinds: tuple = ("float-float", "float64")) -> tuple:
    """Return ``(lambda, z_squared)`` bounds on the difference of two
    computations of the barycentric placement from the same squared distances.

    The two computations take the same three squared distances, with no input
    error, and run the closed form of the placement at the two precisions of
    ``kinds``.  Each one rounds only in its own arithmetic, within the running
    error bounds of items 6 to 8 of the derivation at zero input error.  The
    two bounds of each output add.

    Parameters
    ----------
    squared : sequence of float
        The squared distances to the three anchors.
    triangle : AnchorTriangle
        The anchors.
    kinds : tuple of str
        The two precisions of the computations.

    Returns
    -------
    tuple of float
        The bound on each barycentric coordinate, and the bound on ``z^2``.

    Derived in
    docs/theory/algebra/higham2002accuracy-kuhner1994-residual-rounding.py.
    Ref: higham2002accuracy (Lemma 3.1).
    """
    readings = [{"s2": float(x)} for x in squared]
    zero = [0.0, 0.0, 0.0]
    lam = sum(_lambda_error(readings, triangle, zero, zero, kind) for kind in kinds)
    z_squared = sum(_residual_squared_error(readings, triangle, zero, zero, kind)
                    for kind in kinds)
    return lam, z_squared


def anchor_reading(tree, anchor, w):
    """Return the host's float64 reading of ``tree`` against one anchor, with
    the counts that the rounding bound needs.

    Parameters
    ----------
    tree, anchor : HifukuTree
        The tree and the anchor, with global leaf indices set.
    w : float
        The weight of the topology term of the branch-score distance.

    Returns
    -------
    dict
        ``cosine`` and ``clamped``, the cosine of the shared lengths before and
        after the snap; ``topology``, the normalized Robinson-Foulds term;
        ``s2``, the squared distance; ``w``; ``run``, the longest run of
        shared leaves, which sets the float32 sums on a device; and ``terms``,
        the node count of the two trees.

    Raises
    ------
    ValueError
        If the tree and the anchor share too few taxa, or no branch length on
        the shared taxa, for the distance to be defined.
    """
    from hifuku.metric.branch_score import _shared_parts
    from hifuku.split_core import longest_masked_run

    parts = _shared_parts(tree, anchor)
    if parts is None:
        raise ValueError("the tree shares too few taxa with an anchor for the "
                         "distance to be defined, so no residual follows")
    A, B, C, rf, n_shared = parts
    if A <= 0.0 or C <= 0.0:
        raise ValueError("a tree or an anchor has no branch length on the "
                         "shared taxa, so the distance is not defined")
    cosine = B / math.sqrt(A * C)
    clamped = snapped_cosine(cosine, rf, 2 * n_shared - 3)
    rf_max = 2.0 * n_shared - 6.0
    topology = (rf / rf_max) if rf_max > 0.0 else 0.0
    s2 = (1.0 - w) * (1.0 - clamped) + w * topology
    shared = set(tree.leaf_labels) & set(anchor.leaf_labels)
    is_shared = np.fromiter(
        (tree.names[i] in shared for i in range(tree.n_leaves)),
        dtype=np.bool_, count=tree.n_leaves)
    run = int(longest_masked_run(
        np.ascontiguousarray(tree.left_child, dtype=np.int64),
        np.ascontiguousarray(tree.right_child, dtype=np.int64),
        is_shared, int(tree.n_leaves), int(tree.n_nodes)))
    return {"cosine": cosine, "clamped": clamped, "topology": topology,
            "s2": s2 if s2 > 0.0 else 0.0, "w": w, "run": run,
            "terms": int(tree.n_nodes + anchor.n_nodes)}


def _cosine_factor(kind, run, terms):
    """``(rho, F_lo)``: the computed cosine lies within a relative ``rho`` of the
    exact one, and is at least ``F_lo`` times it.

    Each of A, B and C is off by a relative factor in an interval, and the
    cosine ``B / sqrt(A C)`` is monotone in each factor, so its extremes lie at
    the corners.  Sections 2 and 3 of the derivation.
    """
    u32 = UNIT_ROUNDOFF["float32"]
    v = UNIT_ROUNDOFF["float64"]
    if kind == "float-float":
        # Float32 runs, float-float sums of A and B, the host's C split, and
        # cos = B rsqrt(A) rsqrt(C).  Section 3 of the derivation.
        uf, rho, ds = UNIT_ROUNDOFF["float-float"], ff_rsqrt_error(), FF_SPLIT_ERROR
        g = gamma_bound(run - 1, u32)
        ga, gb, gc = gamma_bound(terms, uf), gamma_bound(terms, uf), gamma_bound(terms - 1, v)
        a = ((1 - g) ** 2 * (1 - ga), (1 + g) ** 2 * (1 + ga))
        b = ((1 - g) * (1 - u32) * (1 - gb), (1 + g) * (1 + u32) * (1 + gb))
        c = ((1 - u32) ** 2 * (1 - gc) * (1 - ds), (1 + u32) ** 2 * (1 + gc) * (1 + ds))
        f_hi = b[1] * (1 + rho) ** 2 * (1 + uf) ** 2 / math.sqrt(a[0] * c[0])
        f_lo = b[0] * (1 - rho) ** 2 * (1 - uf) ** 2 / math.sqrt(a[1] * c[1])
        return max(f_hi - 1.0, 1.0 - f_lo), f_lo
    if kind == "float32":
        g = gamma_bound(run - 1, u32)
        ga, gb, gc = (gamma_bound(terms + 2, v), gamma_bound(terms + 1, v),
                      gamma_bound(terms - 1, v))
        a = ((1 - g) ** 2 * (1 - ga), (1 + g) ** 2 * (1 + ga))
        b = ((1 - g) * (1 - u32) * (1 - gb), (1 + g) * (1 + u32) * (1 + gb))
        c = ((1 - u32) ** 2 * (1 - gc), (1 + u32) ** 2 * (1 + gc))
    else:
        if terms * terms * v > COMPENSATED_SUM_LIMIT:
            raise ValueError(
                f"a compensated sum of {terms} terms is past the length at "
                f"which its rounding bound holds")
        g = gamma_bound(run, v)
        comp = COMPENSATED_SUM_TERM * v
        a = ((1 - g) ** 2 * (1 - v) * (1 - comp),
             (1 + g) ** 2 * (1 + v) * (1 + comp))
        b = ((1 - g) * (1 - v) * (1 - comp), (1 + g) * (1 + v) * (1 + comp))
        c = ((1 - v) * (1 - comp), (1 + v) * (1 + comp))
    f_hi = b[1] * (1 + v) / (math.sqrt(a[0] * c[0] * (1 - v)) * (1 - v))
    f_lo = b[0] * (1 - v) / (math.sqrt(a[1] * c[1] * (1 + v)) * (1 + v))
    return max(f_hi - 1.0, 1.0 - f_lo), f_lo


def _squared_distance_error(reading, kind):
    """A bound on how far a reading at ``kind`` puts one squared distance from
    the exact one.  Sections 4 and 5 of the derivation.

    A float64 reading is the host engine's, whose metric returns a distance that
    the chart squares again, which adds a relative ``gamma_3``.  A float-float
    reading splits its float64 weights into two float32 parts and forms the
    distance in float-float.
    """
    v = UNIT_ROUNDOFF["float64"]
    g3 = gamma_bound(3, v)
    rho, _f_lo = _cosine_factor(kind, reading["run"], reading["terms"])
    rho_ref, f_lo_ref = _cosine_factor("float64", reading["run"],
                                       reading["terms"])
    if kind == "float-float":
        unit = UNIT_ROUNDOFF["float-float"]
        theta = (1 + v) * (1 + FF_SPLIT_ERROR) * (1 + unit) ** 2 - 1
    else:
        unit, theta = v, g3
    # Bounds on the exact cosine and on one minus its clamped value, from the
    # float64 reading and its own interval.
    cosine = abs(reading["cosine"]) / f_lo_ref
    one_minus = abs(1.0 - reading["clamped"]) + cosine * rho_ref
    d_length = cosine * rho + unit * (one_minus + cosine * rho)
    weight = 1.0 - reading["w"]
    topology = reading["w"] * reading["topology"] / (1.0 - g3)
    error = weight * d_length + theta * (weight * (one_minus + d_length) + topology)
    if kind == "float64":
        error += g3 * (reading["s2"] + 2.0 * error)
    return error


def _position_error(readings, triangle, errors, reference_errors, kind):
    """The chart position X of a reading and the bounds on its error.

    ``x_err`` bounds the rounding of the closed form that forms X from the
    reading's squared distances, and ``d_x`` how far squared distances within
    ``errors`` of the exact ones move X.  The closed form runs in float64 for
    the float32 and float64 kinds and in float-float, with its float64
    constants split, for the float-float kind.  Sections 6 and 7 of the
    derivation.
    """
    from hifuku.anchor_triangle import trilateration_arrays

    v = UNIT_ROUNDOFF["float64"]
    if kind == "float-float":
        unit, split = UNIT_ROUNDOFF["float-float"], FF_SPLIT_ERROR
    else:
        unit, split = v, 0.0
    A_inv, _mbary, rhs_off, _p3 = trilateration_arrays(triangle)
    s = [r["s2"] for r in readings]
    D = list(errors)
    spread = [e + e_ref for e, e_ref in zip(errors, reference_errors)]

    def rounded(magnitude, operand_error):
        """err <= unit (magnitude + err) + operand_error, solved for err."""
        return (unit * magnitude + operand_error) / (1.0 - unit)

    d_mag = [abs(s[1] - s[0]) + spread[1] + spread[0],
             abs(s[2] - s[0]) + spread[2] + spread[0]]
    d_err = [rounded(d_mag[0], 0.0), rounded(d_mag[1], 0.0)]
    r_mag = [abs(rhs_off[0] - (s[1] - s[0])) + spread[1] + spread[0],
             abs(rhs_off[1] - (s[2] - s[0])) + spread[2] + spread[0]]
    r_err = [rounded(r_mag[0], d_err[0] + split * abs(rhs_off[0])),
             rounded(r_mag[1], d_err[1] + split * abs(rhs_off[1]))]

    x_mag, x_err = [], []
    for row in range(2):
        m0, m1 = abs(A_inv[2 * row]), abs(A_inv[2 * row + 1])
        p0_err = rounded(m0 * r_mag[0], m0 * r_err[0] + split * m0 * (r_mag[0] + r_err[0]))
        p1_err = rounded(m1 * r_mag[1], m1 * r_err[1] + split * m1 * (r_mag[1] + r_err[1]))
        magnitude = m0 * r_mag[0] + m1 * r_mag[1]
        x_mag.append(magnitude)
        x_err.append(rounded(magnitude, p0_err + p1_err))
    frobenius = math.sqrt(float(np.dot(A_inv, A_inv)))
    d_x = frobenius * math.hypot(D[1] + D[0], D[2] + D[0])
    return {"unit": unit, "split": split, "rounded": rounded, "x_mag": x_mag,
            "x_err": x_err, "d_x": d_x, "s": s, "spread": spread, "D": D}


def _lambda_error(readings, triangle, errors, reference_errors, kind):
    """A bound on how far a reading puts each barycentric coordinate.

    The coordinates are lambda = M_bary (X - P3), linear in X, so squared
    distances that move X by d_x move them by at most ||M_bary||_F d_x, and
    their own rounding follows the running bound of the closed form.
    Sections 6 and 7 of the derivation.
    """
    from hifuku.anchor_triangle import trilateration_arrays

    p = _position_error(readings, triangle, errors, reference_errors, kind)
    rounded, split = p["rounded"], p["split"]
    _a_inv, M, _rhs_off, P3 = trilateration_arrays(triangle)
    dx_mag = [p["x_mag"][row] + abs(P3[row]) for row in range(2)]
    dx_err = [rounded(dx_mag[row], p["x_err"][row] + split * abs(P3[row])) for row in range(2)]
    worst = 0.0
    for row in range(2):
        m0, m1 = abs(M[2 * row]), abs(M[2 * row + 1])
        p0 = rounded(m0 * dx_mag[0], m0 * dx_err[0] + split * m0 * (dx_mag[0] + dx_err[0]))
        p1 = rounded(m1 * dx_mag[1], m1 * dx_err[1] + split * m1 * (dx_mag[1] + dx_err[1]))
        magnitude = m0 * dx_mag[0] + m1 * dx_mag[1]
        error = rounded(magnitude, p0 + p1)
        if kind == "float-float":
            # The host forms the float64 value of the two parts: one rounding.
            error += UNIT_ROUNDOFF["float64"] * (magnitude + error)
        worst = max(worst, error)
    return math.sqrt(float(np.dot(M, M))) * p["d_x"] + worst


def lambda_tolerance(tree, triangle, taxon_table, first: str,
                     second: str) -> tuple[np.ndarray, float]:
    """Return a float64 reading of ``(lambda1, lambda2)`` for ``tree``, and a bound
    on how far two readings made at the precisions ``first`` and ``second`` can
    put either coordinate.

    The readings are those of :func:`z_squared_tolerance`, and the bound is the
    sum of the two readings' distances from the exact coordinates.

    Raises
    ------
    ValueError
        For the reasons of :func:`z_squared_tolerance`.

    Ref: higham2002accuracy, kuhner1994branch, robinson1981rf.
    """
    from hifuku.anchor_triangle import barycentric_from_squared
    from hifuku.archive import _set_global_leaf_indices

    from hifuku.metric.branch_score import require_branch_score_metric
    require_branch_score_metric(triangle.tree_metric, "the precision check")
    coarser(first, second)
    _set_global_leaf_indices(tree, taxon_table)
    anchors = (triangle.r1, triangle.r2, triangle.r3)
    for anchor in anchors:
        _set_global_leaf_indices(anchor, taxon_table)
    w = float(triangle.tree_metric.w)
    readings = [anchor_reading(tree, anchor, w) for anchor in anchors]
    errors = {kind: [_squared_distance_error(r, kind) for r in readings]
              for kind in FLOAT_TYPES}
    lambdas, _z = barycentric_from_squared(*(r["s2"] for r in readings), triangle)
    bound = sum(_lambda_error(readings, triangle, errors[kind], errors["float64"], kind)
                for kind in (first, second))
    return np.asarray(lambdas[:2], dtype=np.float64), bound


# The largest slope of the divergence of one quartet in its scaled length,
# (2/3) log2 3, and the largest value of G(x) = (x/3) e^-x (2 log2 3 + x/ln 2),
# at the positive root of B x^2 + (A - 2B) x - A with A = 2 log2 3, B = 1/ln 2.
# Derived in docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-
# rounding.py, section 3, and lin1991divergence-higham2002accuracy-quartet-
# mean-length-sensitivity.py, section 4.
_QUARTET_SLOPE_MAX = 2.0 / 3.0 * math.log2(3.0)
_G_A, _G_B = 2.0 * math.log2(3.0), 1.0 / math.log(2.0)
_G_X = (-(_G_A - 2 * _G_B) + math.sqrt((_G_A - 2 * _G_B) ** 2 + 4 * _G_A * _G_B)) / (2 * _G_B)
_QUARTET_G_MAX = _G_X / 3.0 * math.exp(-_G_X) * (_G_A + _G_B * _G_X)


def _quartet_arithmetic(kind):
    """The unit roundoff and the ARITHMETIC_ERROR figures of ``kind``.

    Raises
    ------
    ValueError
        If ``kind`` is unrecorded or unknown, or is a precision that the
        quartet bound does not cover.
    """
    coarser(kind, kind)
    if kind not in ARITHMETIC_ERROR:
        raise ValueError(
            f"the quartet bound covers 'float32' and 'float64', and not "
            f"{kind!r}.  The quartet distance has no float-float form.")
    return UNIT_ROUNDOFF[kind], ARITHMETIC_ERROR[kind]


def _scale_errors(unit, division, path_edges, depth):
    """``(delta, sigma)``: the relative errors of the scaled lengths and of the
    mean total length.  Section 1 of the derivation."""
    total = gamma_bound(path_edges + 1 + depth, unit)
    delta = ((1.0 + gamma_bound(path_edges, unit)) * (1.0 + division) * (1.0 + unit) ** 2
             / ((1.0 - total) * (1.0 - division)) - 1.0)
    sigma = (1.0 + total) * (1.0 + division) - 1.0
    return delta, sigma


def _divergence_error(kind, delta_1, delta_2):
    """``(A, c_n)``: one divergence of two distributions is within
    ``A + c_n J`` of the exact one, when the scaled lengths of the two trees
    have relative errors at most ``delta_1`` and ``delta_2``.  Sections 2 and
    4 to 6 of the rounding derivation."""
    unit, figures = _quartet_arithmetic(kind)
    division = figures["division"]
    e0, e1 = figures["exp"]
    a_log, r_log = figures["log"]
    eps_pi = _QUARTET_SLOPE_MAX * (e0 + division) + e1 * _QUARTET_G_MAX + unit
    e_jsd = (2.0 * unit + division + a_log) / math.log(2.0) + 2.0 * r_log + 8.0 * unit
    c_norm = r_log + division + unit
    small = 4.0 * figures["min_normal"]
    tau = 8.0 * small * (1.0 + math.log(1.0 / small)) / math.log(2.0)
    shape = (e_jsd + 2.0 * eps_pi + tau
             + _QUARTET_G_MAX * (delta_1 / (1.0 - delta_1) + delta_2 / (1.0 - delta_2)))
    return shape, c_norm


def quartet_reduction_depth(n_quartets: int, threads: int) -> int:
    """Return the depth of a device reduction of ``n_quartets`` terms.

    Each of ``threads`` threads adds the terms t, t + T, t + 2T, ... in a
    chain, and a tree of ceil(log2 T) levels then adds the T partial sums.
    One term passes through at most ``ceil(N / T) - 1 + ceil(log2 T)``
    additions.  An addition of a zero partial sum is exact, so the value is
    also a bound when T is larger than N.

    Derived in
    docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py,
    section 1c.

    Raises
    ------
    ValueError
        If ``threads`` or ``n_quartets`` is less than 1.
    """
    if threads < 1 or n_quartets < 1:
        raise ValueError(f"a reduction of {n_quartets} terms on {threads} threads "
                         f"has no depth: both must be at least 1.")
    return -(-n_quartets // threads) - 1 + (threads - 1).bit_length()


def _quartet_depth(n_quartets, kind, sum_depth, threads):
    """The reduction depth that the bound uses.

    At float64 the default is N - 1, which holds for every order of
    summation.  At float32 the depth sets most of the bound, so the caller
    must give it, or the thread count from which it follows.
    """
    if sum_depth is not None and threads is not None:
        raise ValueError("give sum_depth or threads, not both.")
    if sum_depth is not None:
        return int(sum_depth)
    if threads is not None:
        return quartet_reduction_depth(n_quartets, int(threads))
    if kind == "float64":
        return n_quartets - 1
    raise ValueError(
        f"a quartet bound at {kind} needs the depth of the device reduction: "
        f"give sum_depth or threads.  The default of N - 1 would give a bound "
        f"too large to detect a wrong scale constant.")


def quartet_squared_distance_error(n_quartets: int, kind: str, squared_distance: float,
                                   path_edges: int, rho: float = QUARTET_RHO,
                                   sum_depth: int | None = None,
                                   threads: int | None = None,
                                   k_error: float = 0.0) -> float:
    """Return a bound on the rounding error of one computed quartet ``d^2``.

    The bound is on the distance between ``d^2`` computed at precision
    ``kind`` and the exact ``d^2`` of the same two trees on the same sample.
    The computation is that of :mod:`hifuku.metric.quartet_reference`: the
    columns, the mean total length s, the scaled lengths x = k (c / s), the
    distributions, the divergences, the two reductions over the sample, the
    rate term and the mixture.  The bound is
    ``(alpha v + beta) / (1 - alpha)``, with ``v = squared_distance``.

    At "float64", both trees are read on the host.  At "float32", the first
    tree is read on a device.  The device holds each edge length, k and rho
    in float32, and computes every step in float32 with the functions of
    ``ARITHMETIC_ERROR["float32"]``.  It evaluates each divergence term as
    ``a log(2a / (a + b))``, and gives exactly 0 at a = 0 or a = b, where the
    exact term is 0.  It can form each scaled length as ``(k / s) c``, which
    has the same rounding factors as ``k (c / s)`` (section 1a of the
    derivation).  WGSL has no log1p, so the float32 figures have
    no source for a log1p.  A device that uses log1p needs its own sourced
    figure, and the bound does not cover it.  The host evaluates each term as
    ``a log1p(e)``, with ``e = (a - b) / (a + b)``.  The second tree can be
    read on the device in the same way, or on the host in float64 and held
    in float32 (the anchor tables).  The bound covers both.  It also covers
    a device that takes the central lengths and s of either tree from the
    host in float64, each rounded once to float32, and forms the scaled
    lengths itself (the pair kernel), when ``path_edges`` is at least 2 and
    ``path_edges + n_quartets + 1`` is at most 2^28 (section 1d).  The
    section gives the condition as ``k_e + N + 1 <= u / (2 w)``, with the
    float64 division error equal to w.  With u = 2^-24 and w = 2^-53, the
    limit is 2^28.

    The scale error, the reductions and the rate-term error are rigorous.
    The evaluation of the distributions, of one divergence and of H^2 is
    first order: the bound drops products of two rounding errors there.  The
    bound assumes rounding to nearest for +, - and *, and every nonzero edge
    length a normal number at precision ``kind``.

    The function figures are those of ``ARITHMETIC_ERROR``.  At float64 the
    library figure for log, 4u, comes from the table of known maximum errors
    of the GNU C Library manual, which lists measured errors, not
    guarantees.  At float32 the figures are those of the WGSL specification.
    The CUDA float32 functions without fastmath are within them by the
    accuracy tables of the CUDA guide, which are also measured, not
    guaranteed.

    Derived in
    docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py.
    Ref: higham2002accuracy (Lemmas 3.1 and 3.3; eqs. (3.4) and (3.5));
    endres2003metric (Definition 1); w3c2026wgsl (section 15.7.4.1);
    glibc_manual (known maximum errors of the math functions);
    cuda_math_accuracy (section 5.6, the accuracy tables).

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    kind : str
        The precision of the computation, "float32" or "float64".
    squared_distance : float
        The exact ``d^2``, a ``d^2`` computed at precision ``kind``, or an
        upper bound on the exact ``d^2``.
    path_edges : int
        The largest number of edges that one central length or one pendant
        length of either tree adds.  The number of edges of the larger tree,
        ``n_nodes - 1``, is such a number.
    rho : float
        The weight of the rate term, in [0, 1].
    sum_depth : int or None
        The largest number of additions through which one term passes in the
        reduction of the N totals and in the reduction of the N divergences.
    threads : int or None
        The thread count of a device that adds a chain of terms in each
        thread and then adds the partial sums by a tree.  The depth is then
        :func:`quartet_reduction_depth`.  Give ``sum_depth`` or ``threads``,
        not both.  At "float32" one of the two is necessary.  At "float64"
        the default depth is N - 1, which holds for every order of summation.
    k_error : float
        A bound on the relative difference between the k_F of the reading
        and the k_F of the exact ``d^2``, from
        :func:`quartet_scale_constant_error`.  The scaled lengths of both
        trees then have relative errors of at most
        ``(1 + delta)(1 + k_error) - 1``
        (docs/theory/algebra/higham2002accuracy-quartet-host-quality.py,
        section 2).  0, the default, when the reading uses the k_F of the
        exact ``d^2``.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``kind`` is unrecorded, unknown or "float-float", if the call at
        "float32" gives neither ``sum_depth`` nor ``threads``, if it gives
        both, if ``k_error`` is not in [0, 1), or if a ``k u`` or ``alpha``
        reaches 1, where the bound has no meaning.
    """
    unit, figures = _quartet_arithmetic(kind)
    depth = _quartet_depth(n_quartets, kind, sum_depth, threads)
    division, root = figures["division"], figures["sqrt"]
    kappa = float(k_error)
    if not (math.isfinite(kappa) and 0.0 <= kappa < 1.0):
        raise ValueError(f"k_error must be in [0, 1), not {kappa}.")

    delta_1, sigma_1 = _scale_errors(unit, division, path_edges, depth)
    # The second tree can come from the host in float64, held at ``kind``.
    host_delta, host_sigma = _scale_errors(UNIT_ROUNDOFF["float64"],
                                           ARITHMETIC_ERROR["float64"]["division"],
                                           path_edges, n_quartets - 1)
    delta_2 = max(delta_1, (1.0 + host_delta) * (1.0 + unit) - 1.0)
    sigma_2 = max(sigma_1, (1.0 + host_sigma) * (1.0 + unit) - 1.0)
    if kappa > 0.0:
        delta_1 = (1.0 + delta_1) * (1.0 + kappa) - 1.0
        delta_2 = (1.0 + delta_2) * (1.0 + kappa) - 1.0

    shape, c_norm = _divergence_error(kind, delta_1, delta_2)
    # Section 7: the rate term.
    rate = (-math.log1p(-sigma_1) - math.log1p(-sigma_2)) / 4.0 + 2.0 * root
    # Sections 8 and 9: the reductions, the mixture and the solved form.
    alpha = gamma_bound(depth, unit) + 2.0 * division + c_norm + 7.0 * unit
    beta = (1.0 - rho) * shape + rho * (rate + unit)
    if alpha >= 1.0:
        raise ValueError(
            f"a quartet distance on {n_quartets} quartets has no rounding bound "
            f"at {kind}, because alpha reaches 1.")
    return (alpha * float(squared_distance) + beta) / (1.0 - alpha)


def quartet_distance_error(n_quartets: int, kind: str, distance: float, path_edges: int,
                           rho: float = QUARTET_RHO, sum_depth: int | None = None,
                           threads: int | None = None, k_error: float = 0.0) -> float:
    """Return a bound on the rounding error of one computed quartet distance d.

    The computed d is the square root of the computed ``d^2``.  With Delta
    the bound of :func:`quartet_squared_distance_error`, the bound on d is
    ``m + u_s (distance / (1 - u_s) + m)`` with
    ``m = min(Delta (1 + u_s) / distance, sqrt(Delta))`` and u_s the error of
    the square root.  The minimum holds for every distance, zero included,
    because ``|sqrt(a) - sqrt(b)|`` is at most ``|a - b| / sqrt(b)`` and at
    most ``sqrt(|a - b|)``.

    Derived in
    docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py,
    section 10.  Ref: higham2002accuracy (Lemma 3.1).

    Parameters
    ----------
    n_quartets, kind, path_edges, rho, sum_depth, threads, k_error
        As for :func:`quartet_squared_distance_error`.
    distance : float
        The exact d, or a d computed at precision ``kind``.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        For the reasons of :func:`quartet_squared_distance_error`.
    """
    _unit, figures = _quartet_arithmetic(kind)
    root = figures["sqrt"]
    d = float(distance)
    upper = d / (1.0 - root)
    squared = quartet_squared_distance_error(n_quartets, kind, upper * upper, path_edges,
                                             rho, sum_depth, threads, k_error)
    lipschitz = squared * (1.0 + root) / d if d > 0.0 else math.inf
    m = min(lipschitz, math.sqrt(squared))
    return m + root * (upper + m)


def quartet_lambda_error(squared_distances, triangle, n_quartets: int, kind: str,
                         path_edges: int, rho: float = QUARTET_RHO,
                         sum_depth: int | None = None,
                         placement: str = "float64",
                         threads: int | None = None) -> float:
    """Return a bound on how far one quartet reading puts each barycentric
    coordinate from the exact one.

    The reading computes the three squared distances from a tree to the
    anchors of ``triangle`` at precision ``kind``, and places the tree with
    the closed form of :func:`hifuku.anchor_triangle.barycentric_from_squared`
    at precision ``placement``: "float64" for the host and the CUDA engine,
    "float-float" for the WGSL engine.  The function bounds each squared
    distance with :func:`quartet_squared_distance_error`, and moves the
    bounds to the coordinates with the placement bound of
    :func:`lambda_tolerance`.  Two readings differ by at most the sum of
    their two bounds.

    Derived in
    docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py
    and docs/theory/algebra/higham2002accuracy-kuhner1994-residual-rounding.py,
    sections 6 and 7.  Ref: higham2002accuracy (Lemma 3.1).

    Parameters
    ----------
    squared_distances : sequence of float
        The three squared distances of the float64 reference reading of the
        tree, to anchors 1, 2 and 3.
    triangle : AnchorTriangle
        The chart.  Only its vertices are used.
    n_quartets, kind, path_edges, rho, sum_depth, threads
        As for :func:`quartet_squared_distance_error`, for the reading.
    placement : str
        The precision of the closed form, "float64" or "float-float".

    Returns
    -------
    float

    Raises
    ------
    ValueError
        For the reasons of :func:`quartet_squared_distance_error`, or if
        ``placement`` is not "float64" or "float-float".
    """
    if placement not in ("float64", "float-float"):
        raise ValueError(f"the placement runs in 'float64' or 'float-float', and "
                         f"not in {placement!r}.")
    values = [float(v) for v in squared_distances]
    reference = [quartet_squared_distance_error(n_quartets, "float64", v, path_edges, rho)
                 for v in values]
    # The reference value plus its bound is an upper bound on the exact d^2.
    errors = [quartet_squared_distance_error(n_quartets, kind, v + e, path_edges, rho,
                                             sum_depth, threads)
              for v, e in zip(values, reference)]
    readings = [{"s2": v} for v in values]
    return _lambda_error(readings, triangle, errors, reference, placement)


def _residual_squared_error(readings, triangle, errors, reference_errors, kind):
    """A bound on how far a reading whose squared distances are within
    ``errors`` of the exact ones puts ``z^2``.  Sections 6 to 8 of the
    derivation.

    The closed form is bounded by running error analysis, in float64 for the
    float32 and float64 kinds and in float-float, with its float64 constants
    split, for the float-float kind.  The magnitude of each intermediate is
    taken at the reference squared distances and inflated by how far the
    reading's inputs can lie from them.
    """
    v = UNIT_ROUNDOFF["float64"]
    g3 = gamma_bound(3, v)
    p = _position_error(readings, triangle, errors, reference_errors, kind)
    unit, split, rounded = p["unit"], p["split"], p["rounded"]
    x_mag, x_err, s, spread, D = p["x_mag"], p["x_err"], p["s"], p["spread"], p["D"]
    P1 = triangle.P1

    q_mag, q_err = [], []
    for row in range(2):
        du_mag = x_mag[row] + abs(P1[row])
        du_err = rounded(du_mag, x_err[row] + split * abs(P1[row]))
        square = du_mag * du_mag
        q_mag.append(square)
        q_err.append(rounded(square, du_err * (2.0 * du_mag + du_err)))
    sum_mag = q_mag[0] + q_mag[1]
    sum_err = rounded(sum_mag, q_err[0] + q_err[1])
    c_mag = sum_mag + s[0] + spread[0]
    c_err = rounded(c_mag, sum_err)

    d_x = p["d_x"]
    x_exact = math.sqrt(q_mag[0] + q_mag[1])
    d_z2 = D[0] + 2.0 * x_exact * d_x + d_x * d_x
    if kind == "float-float":
        # z = (-c) rsqrt(-c) in float-float, squared on the host in float64, or
        # 0 below the lower end of FF_RSQRT_DOMAIN.  Section 8 of the derivation.
        storage = (1 + ff_rsqrt_error()) ** 2 * (1 + unit) ** 2 * (1 + v) ** 3 - 1
        return c_err + d_z2 + storage * (c_mag + c_err) + FF_RSQRT_DOMAIN[0]
    return c_err + d_z2 + g3 * (c_mag + c_err)


# -- two readings of k_F, the quality and the floor ------------------------------
#
# A reading is one evaluation of a quantity by one program on the same float64
# edge lengths.  Each function below bounds the difference of two readings at
# precision ``kind``: the sum of the bounds of the two readings against one
# reference value.  Derived in
# docs/theory/algebra/higham2002accuracy-quartet-host-quality.py.

def _two_readings(relative: float) -> float:
    """Two readings, each within ``relative`` of a reference value, differ by
    at most ``2 relative / (1 - relative)`` of one of them.  Section 1b."""
    if relative >= 1.0:
        raise ValueError(f"a relative bound of {relative} has no meaning: it reaches 1.")
    return 2.0 * relative / (1.0 - relative)


def _mean_length_errors(n_quartets, path_edges, kind):
    """``(sigma_s, sigma_c)``: the relative errors of one reading of s and of
    cbar.  Section 1a."""
    unit, figures = _quartet_arithmetic(kind)
    division = figures["division"]
    n, edges = int(n_quartets), int(path_edges)
    if n < 1 or edges < 1:
        raise ValueError(f"a mean length needs at least one quartet and one edge, "
                         f"not {n} quartets and {edges} edges.")
    total = (1.0 + gamma_bound(edges + n, unit)) * (1.0 + division) - 1.0
    central = (1.0 + gamma_bound(edges + n - 1, unit)) * (1.0 + division) - 1.0
    return total, central


def quartet_mean_total_length_error(n_quartets: int, path_edges: int, kind: str) -> float:
    """Return a bound on the relative difference of two readings of s.

    s is the mean total quartet length of one tree on a sample of N
    quartets: the sum of c_q + p_q in any order, divided by N.  Two readings
    s_1 and s_2 at precision ``kind`` satisfy |s_1 - s_2| <= bound * s_1.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-host-quality.py,
    sections 1a and 1b.  Ref: higham2002accuracy (Lemma 3.1; eq. (3.4)).

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    path_edges : int
        The largest number of edges that one central or pendant length adds.
    kind : str
        The precision of both readings, "float32" or "float64".

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``kind`` is not a precision of the quartet bound, if N or
        ``path_edges`` is less than 1, or if a ``k u`` reaches 1.
    """
    return _two_readings(_mean_length_errors(n_quartets, path_edges, kind)[0])


def quartet_mean_central_length_error(n_quartets: int, path_edges: int, kind: str) -> float:
    """Return a bound on the relative difference of two readings of cbar.

    cbar is the mean central quartet length of one tree on a sample of N
    quartets: the sum of the c_q in any order, divided by N.  Two readings
    satisfy |cbar_1 - cbar_2| <= bound * cbar_1.  The bound is at most the
    bound of :func:`quartet_mean_total_length_error`.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-host-quality.py,
    sections 1a and 1b.  Ref: higham2002accuracy (Lemma 3.1; eq. (3.4)).

    Parameters
    ----------
    n_quartets, path_edges, kind
        As for :func:`quartet_mean_total_length_error`.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        For the reasons of :func:`quartet_mean_total_length_error`.
    """
    return _two_readings(_mean_length_errors(n_quartets, path_edges, kind)[1])


def quartet_scale_constant_error(anchor_sizes: list[tuple[int, int]], kind: str,
                                 k: float) -> float:
    """Return a bound on the relative difference of two readings of k_F.

    k_F = x* exp((1/n) sum_A ln(s_A / cbar_A)) over the n anchors, as
    :func:`hifuku.metric.quartet.scale_constant` computes it.  Two readings
    k_1 and k_2 at precision ``kind`` satisfy |k_1 - k_2| <= bound * k_1.
    The bound holds for any order of the sums, and for a sum of the logs by
    ``math.fsum`` or by plain additions.

    The bound depends on the magnitude of the logs, so it reads ln(k / x*).
    Each ln(s_A / cbar_A) is at least 0, and their mean m is ln(k_F / x*).
    The bound uses M = max(ln(k / x*), 0) + 1 as an upper bound on the exact
    m.  This step needs two conditions, and the function checks both:
    -ln(1 - rho(M)) <= 1, and the slope of rho in m is below 1 - rho up to
    m_max = ln(Omega N / mu).  Omega is the largest finite number at
    ``kind``, mu the smallest normal number and N the largest N_A.  The
    exact m is at most m_max, because each exact s_A is at most Omega and
    each exact cbar_A is at least mu / N_A.  Both conditions hold at float32
    and at float64 while n u is small.  The slope is then a few multiples of
    (n + 10) u, and m_max times the slope of the log mean error stays far
    below 1.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-host-quality.py,
    section 1.  Ref: higham2002accuracy (Lemma 3.1; eqs. (3.4) and (4.4)).

    Parameters
    ----------
    anchor_sizes : list of (int, int)
        For each anchor, (N_A, path_edges_A): the number of quartets of its
        sample, and the largest number of edges that one central or pendant
        length of the anchor adds.
    kind : str
        The precision of both readings, "float32" or "float64".
    k : float
        k_F from one reading, k_1.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If there is no anchor, if ``k`` is not positive and finite, for the
        reasons of :func:`quartet_mean_total_length_error`, or if a
        condition of section 1g fails.
    """
    from hifuku.precision.metric import QUARTET_X_STAR

    unit, figures = _quartet_arithmetic(kind)
    division = figures["division"]
    e0, e1 = figures["exp"]
    a_log, r_log = figures["log"]
    sizes = [(int(a), int(b)) for a, b in anchor_sizes]
    if not sizes:
        raise ValueError("the scale constant needs at least one anchor.")
    k = float(k)
    if not (math.isfinite(k) and k > 0.0):
        raise ValueError(f"k_F must be positive and finite, not {k}.")
    # Section 1c: the error of each log ratio before the library log.
    lambdas = []
    for n_quartets, edges in sizes:
        total, central = _mean_length_errors(n_quartets, edges, kind)
        lambdas.append(-math.log1p(-total) - math.log1p(-division) - math.log1p(-central))
    n = len(sizes)
    lambda_mean = math.fsum(lambdas) / n
    g = gamma_bound(n - 1, unit)
    eps_slope = (1.0 + division) * (r_log + g * (1.0 + r_log)) + division

    def bound_at(m):
        """``(rho, d rho / dm)`` at an upper bound m on the exact log mean.
        Sections 1d to 1g: the logs, their sum, the mean, exp and the
        product."""
        mean_error = a_log + r_log * m + (1.0 + r_log) * lambda_mean
        eps_m = (1.0 + division) * (mean_error + g * (m + mean_error)) + division * m
        scale = (1.0 + unit) ** 2 * math.exp(eps_m)
        rho = scale * (1.0 + e0 + e1 * (m + eps_m)) - 1.0
        slope = scale * (e1 * (1.0 + eps_slope) + (1.0 + e0 + e1 * (m + eps_m)) * eps_slope)
        return rho, slope

    # Section 1g: every exact s_A is at most the largest finite number and
    # every exact cbar_A at least mu / N_A, so the exact log mean is at most
    # m_max.  rho must stay a valid bound up to m_max.
    finite = np.finfo(np.float32 if kind == "float32" else np.float64).max
    m_max = (math.log(float(finite)) + math.log(max(a for a, _b in sizes))
             - math.log(figures["min_normal"]))
    rho_max, slope_max = bound_at(m_max)
    rho, _slope = bound_at(max(math.log(k / QUARTET_X_STAR), 0.0) + 1.0)
    if rho >= 1.0 or -math.log1p(-rho) > 1.0 or rho_max >= 1.0 or slope_max >= 1.0 - rho_max:
        raise ValueError(f"the scale constant of {n} anchors has no rounding bound "
                         f"at {kind}: the bound {rho} is too large.")
    return _two_readings(rho)


def _shape_and_baseline_terms(n_quartets, kind, path_edges, k_error):
    """``(alpha_S, alpha_E, A_1, A_2)`` for two readings of S and E0.

    The first reading has scaled lengths within delta of the reference, and
    the second within delta' = (1 + delta)(1 + kappa) - 1 (section 2).  S is
    within alpha_S S + A and E0 within alpha_E E0 + A, with A the value of
    the reading (section 3).
    """
    unit, figures = _quartet_arithmetic(kind)
    division = figures["division"]
    n = int(n_quartets)
    if n < 1:
        raise ValueError(f"a sample of {n} quartets has no quality.")
    kappa = float(k_error)
    if not (math.isfinite(kappa) and 0.0 <= kappa < 1.0):
        raise ValueError(f"k_error must be in [0, 1), not {kappa}.")
    delta, _sigma = _scale_errors(unit, division, int(path_edges), n - 1)
    delta_2 = (1.0 + delta) * (1.0 + kappa) - 1.0
    a_1, c_norm = _divergence_error(kind, delta, delta)
    a_2, _c = _divergence_error(kind, delta_2, delta_2)
    alpha_s = gamma_bound(n - 1, unit) + division + c_norm
    alpha_e = c_norm + 2.0 * unit + 2.0 * division + gamma_bound(2 * n, unit)
    if max(alpha_s, alpha_e) >= 1.0:
        raise ValueError(f"a sample of {n} quartets has no rounding bound at "
                         f"{kind}, because alpha reaches 1.")
    return alpha_s, alpha_e, a_1, a_2


def _baseline_readings(alpha_e, a_1, a_2, baseline):
    """``(E_lo, eps_1, eps_2)``: a lower bound on the exact E0 and the bounds
    of the two readings, from the value of the first reading.  Sections 3c
    and 4a."""
    e_c = float(baseline)
    eps_1 = (alpha_e * e_c + a_1) / (1.0 - alpha_e)
    eps_2 = alpha_e * (e_c + eps_1) + a_2
    low = e_c - eps_1
    if low - max(eps_1, eps_2) <= 0.0:
        raise ValueError(f"the baseline {e_c} lies within its rounding bound of "
                         f"zero, so the quality has no rounding bound.")
    return low, eps_1, eps_2


def quartet_quality_error(n_quartets: int, kind: str, shape: float, baseline: float,
                          path_edges: int, k_error: float) -> float:
    """Return a bound on the difference of two readings of the quality.

    The quality is q = min(1, max(0, 1 - S / E0)), with S = d_shape^2 and E0
    the baseline of :func:`hifuku.metric.quartet.unrelated_baseline`, as
    :class:`hifuku.metric.quartet.QuartetMetric` computes it.  Each reading
    computes the columns, the scaled lengths, S and E0 itself, at precision
    ``kind``, with sums in any order.  The second reading can use a k_F that
    differs from the first reading's k_F by at most ``k_error`` of it.

    When E0 = 0, both readings give q = 1, because E0 is 0 only when every
    scaled length is 0.  The function then returns 0.

    The scale error and the steps from S and E0 to the quality are
    rigorous.  The divergences and the reductions of S and E0 are first
    order: alpha_S and alpha_E add their relative errors and do not compound
    them.  The assumptions of :func:`quartet_squared_distance_error` hold
    here.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-host-quality.py,
    sections 2 to 4.  Ref: higham2002accuracy (Lemma 3.1; eq. (3.5)).

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    kind : str
        The precision of both readings, "float32" or "float64".
    shape : float
        S from the first reading.
    baseline : float
        E0 from the first reading.
    path_edges : int
        The largest number of edges that one central or pendant length of
        either tree adds.
    k_error : float
        A bound on |k_2 - k_1| / k_1, from :func:`quartet_scale_constant_error`.
        0 when both readings use the same k_F.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``kind`` is not a precision of the quartet bound, if ``k_error``
        is not in [0, 1), if an alpha reaches 1, or if E0 lies within its
        bound of zero.
    """
    if float(baseline) == 0.0:
        return 0.0
    unit, figures = _quartet_arithmetic(kind)
    division = figures["division"]
    alpha_s, alpha_e, a_1, a_2 = _shape_and_baseline_terms(n_quartets, kind, path_edges,
                                                           k_error)
    e_lo, eps_e1, eps_e2 = _baseline_readings(alpha_e, a_1, a_2, baseline)
    s_c = float(shape)
    eps_s1 = (alpha_s * s_c + a_1) / (1.0 - alpha_s)
    s_hi = s_c + eps_s1
    eps_s2 = alpha_s * s_hi + a_2
    total = 0.0
    for eps_s, eps_e in ((eps_s1, eps_e1), (eps_s2, eps_e2)):
        # Section 4: the ratio, its division, the subtraction and the clamp.
        low = e_lo - eps_e
        ratio = eps_s / low + eps_e * s_hi / (e_lo * low)
        total += ratio + division * (s_hi + eps_s) / low + unit
    return total


def _pair_variance_errors(kind, deltas, contrast, v_pair, gram_1, gram_2, n_pairs, m):
    """The bound on V_pair of each reading, from the matrices of the first.

    ``gram_1`` and ``gram_2`` are the :class:`_GramMagnitudes` of the two
    trees.  Section 5 of the derivation.
    """
    unit, figures = _quartet_arithmetic(kind)
    division = figures["division"]
    groups_1, groups_2 = contrast.shape
    count = int(max(gram_1.counts.max(), gram_2.counts.max()))
    terms = max(gram_1.terms, gram_2.terms)
    # Section 5c: H and M.
    eta_h = (1.0 + gamma_bound(terms + 2, unit)) * (1.0 + division) - 1.0
    eta_m = (1.0 + eta_h) ** 2 * (1.0 + gamma_bound(n_pairs, unit)) - 1.0
    # Sections 5a and 5b: the group lengths and Delta.
    offsets = []
    for delta in deltas:
        delta_g = (1.0 + delta) * (1.0 + gamma_bound(count - 1, unit)) * (1.0 + division) - 1.0
        a_g, c_norm = _divergence_error(kind, delta_g, delta_g)
        offsets.append(2.0 * (a_g + c_norm))
    # Section 5d: the magnitudes that cover the inputs of both readings.
    abs_c = np.abs(contrast)
    c_b = abs_c * (1.0 + 2.0 * unit) + sum(offsets)
    m1_b = (1.0 + eta_m) ** 2 * gram_1.gram
    m2_b = (1.0 + eta_m) ** 2 * gram_2.gram
    left = c_b.T @ m1_b
    y_b = left @ c_b
    y_bm = float(np.sum(y_b * m2_b))
    evaluation = gamma_bound(2 * groups_1 + groups_2 * groups_2, unit)
    scale = 9.0 / 8.0 / (m * (m - 3))
    out = []
    for offset in offsets:
        e_c = offset + unit * abs_c
        y_err = e_c.T @ m1_b @ c_b + eta_m * y_b + left @ e_c
        t_err = float(np.sum(y_err * m2_b)) + (eta_m + evaluation) * y_bm
        out.append(scale * t_err * (1.0 + unit) * (1.0 + division)
                   + (unit + division) * (abs(v_pair) + scale * t_err))
    return out


def _quartet_variance_error(kind, delta, w_rows, d_rows, w_cols, d_cols, n):
    """The bound on (1/N^2) sum_q v_q of one order of the trees for one
    reading.  Section 5e of the derivation."""
    # The bound calls the floor's own private helpers, so that the
    # computation it bounds cannot drift away from the computation the
    # floor does.
    from hifuku.metric.quartet import _row_moments_kernel

    unit, figures = _quartet_arithmetic(kind)
    division = figures["division"]
    a, c_norm = _divergence_error(kind, delta, delta)
    e_j = a + c_norm
    e_b = e_j + unit + division
    e_s = 2.0 * e_j + e_j * e_j + 3.0 * unit + division
    first, second = _row_moments_kernel(d_rows[0], d_rows[1], d_cols[0], d_cols[1],
                                        w_cols.astype(np.float64))
    mean = gamma_bound(w_cols.shape[0], unit) + division
    e_f = e_b + mean * first
    e_v = (e_s + mean * second) + (2.0 * first + e_f) * e_f + unit * (first * first + second)
    v = np.maximum(second - first * first, 0.0)
    value = float(np.sum(w_rows * v)) / (n * n)
    return (float(np.sum(w_rows * e_v)) / (n * n)
            + (gamma_bound(w_rows.shape[0], unit) + division) * value)


def quartet_floor_error(quartets, n_taxa: int, top1, x1, top2, x2, baseline: float,
                        kind: str, path_edges: int, k_error: float,
                        bins: int | None = None) -> float:
    """Return a bound on the difference of two readings of the quality floor.

    The floor is the value of :func:`hifuku.metric.quartet.quality_floor` at
    the level QUARTET_QUALITY_DELTA: f = c sqrt(V_pair + V_quartet) / E0.
    Each reading computes the columns, the scaled lengths, the length
    groups, the matrices of V_pair, V_quartet and E0 itself, at precision
    ``kind``, with sums in any order.  The second reading can use a k_F that
    differs from the first reading's k_F by at most ``k_error`` of it.  The
    function reads the magnitudes of the matrices of the first reading from
    the arguments, as :func:`lambda_tolerance` reads its trees, so the bound
    is a running bound on the data.

    The bound holds under one condition: both readings put every quartet of
    each tree in the same length group, as
    :func:`hifuku.metric.quartet.length_groups` labels them.  This covers
    one group for each distinct length and groups by quantiles.  The groups
    change with the scaled lengths, and a quartet that moves to another
    group changes a group length by a step that the bound does not cover.
    The function cannot check the condition.  The caller compares the labels
    of the two readings.

    When E0 = 0, both readings give an infinite floor, and the function
    returns 0.

    The scale error and the Cantelli step are rigorous.  The divergences,
    E0, the matrix products and V_quartet are first order: some of their
    relative errors are added and not compounded.  The assumptions of
    :func:`quartet_squared_distance_error` hold here.
    numpy's exp is assumed to be within the figure of the library exp.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-host-quality.py,
    sections 2, 3, 5 and 6.  Ref: higham2002accuracy (Lemmas 3.1 and 3.3;
    eq. (3.5)); lin1991divergence (Eq. 4.1).

    Parameters
    ----------
    quartets, n_taxa, top1, x1, top2, x2
        As for :func:`hifuku.metric.quartet.floor_variances`, from the first
        reading.
    baseline : float
        E0 from the first reading.
    kind : str
        The precision of both readings, "float32" or "float64".
    path_edges : int
        The largest number of edges that one central or pendant length of
        either tree adds.
    k_error : float
        A bound on |k_2 - k_1| / k_1, from :func:`quartet_scale_constant_error`.
    bins : int or None
        The largest number of length groups of each tree.  None gives
        QUARTET_FLOOR_BINS.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        For the reasons of :func:`quartet_quality_error`.
    """
    from hifuku.constants import QUARTET_FLOOR_BINS, QUARTET_QUALITY_DELTA
    # The bound calls the floor's own private helpers (_floor_parts,
    # _pair_gram, _group_contrast, _pair_variance, _quartet_variance), so that
    # the computation it bounds cannot drift away from the computation the
    # floor does.
    from hifuku.metric import quartet as qm

    if float(baseline) == 0.0:
        return 0.0
    bins = QUARTET_FLOOR_BINS if bins is None else int(bins)
    unit, figures = _quartet_arithmetic(kind)
    division, root = figures["division"], figures["sqrt"]
    f = qm._floor_parts(quartets, n_taxa, top1, x1, top2, x2)
    _alpha_s, alpha_e, a_1, a_2 = _shape_and_baseline_terms(f.n, kind, path_edges,
                                                            k_error)
    e_lo, eps_e1, eps_e2 = _baseline_readings(alpha_e, a_1, a_2, baseline)
    delta, _sigma = _scale_errors(unit, division, int(path_edges), f.n - 1)
    deltas = (delta, (1.0 + delta) * (1.0 + float(k_error)) - 1.0)

    v_pair, pair_errors = 0.0, [0.0, 0.0]
    if f.resolved:
        scale_1, scale_2 = f.scales()
        m_1, g_1, gram_1 = qm._pair_gram(f.pair_index, f.n_pairs, f.top1, f.x1,
                                         scale_1, bins, f.values1, magnitudes=True)
        m_2, g_2, gram_2 = qm._pair_gram(f.pair_index, f.n_pairs, f.top2, f.x2,
                                         scale_2, bins, f.values2, magnitudes=True)
        contrast = qm._group_contrast(g_1, g_2)
        v_pair = qm._pair_variance(m_1, contrast, m_2, f.m)
        pair_errors = _pair_variance_errors(kind, deltas, contrast, v_pair, gram_1,
                                            gram_2, f.n_pairs, f.m)
    v_quartet = max(qm._quartet_variance(f.w1, f.d1, f.w2, f.d2, f.n),
                    qm._quartet_variance(f.w2, f.d2, f.w1, f.d1, f.n))
    quartet_errors = [max(_quartet_variance_error(kind, d, f.w1, f.d1, f.w2, f.d2, f.n),
                          _quartet_variance_error(kind, d, f.w2, f.d2, f.w1, f.d1, f.n))
                      for d in deltas]
    v_c = v_pair + v_quartet
    eps_v = [p + q + unit * (v_c + p + q) for p, q in zip(pair_errors, quartet_errors)]

    # Section 6: the Cantelli step and its final rounding.
    c = math.sqrt((1.0 - QUARTET_QUALITY_DELTA) / QUARTET_QUALITY_DELTA)
    final = (1.0 + unit) ** 2 * (1.0 + division) ** 2 * (1.0 + root) ** 2 - 1.0
    v_lo = max(v_c - eps_v[0], 0.0)
    v_hi = v_c + eps_v[0]
    total = 0.0
    for eps, eps_e in zip(eps_v, (eps_e1, eps_e2)):
        e_low = e_lo - eps_e
        v_low = max(v_lo - eps, 0.0)
        denominator = math.sqrt(v_lo) + math.sqrt(v_low)
        moved = math.sqrt(eps)
        if denominator > 0.0:
            moved = min(moved, eps / denominator)
        change = c * (moved / e_low + math.sqrt(v_hi) * eps_e / (e_lo * e_low))
        total += change + final * c * (math.sqrt(v_hi) + moved) / e_low
    return total


# -- first-order float64 bounds of the quartet reference ---------------------------
#
# The pure Python reference of the quartet distance
# (hifuku.metric.quartet_reference) computes in float64.  The functions below
# bound its rounding error to first order in the unit roundoff u, and the
# differences between it and the closed forms or the compiled kernels that the
# tests compare it with.  u_f is the relative error of the C library functions
# exp, log, log1p, log2 and cosh in float64, from ARITHMETIC_ERROR.  A bound
# that takes a largest scaled length uses HOST_EXP_ERROR as the error of exp,
# and refuses a length outside HOST_EXP_DOMAIN.  Products
# of error terms are dropped.  Each function names the derivation of its
# bound.

_QR_UNIT = UNIT_ROUNDOFF["float64"]
_QR_LIBRARY = ARITHMETIC_ERROR["float64"]["log"][1]


def _qr_gamma(k: int) -> float:
    return gamma_bound(k, _QR_UNIT)


def quartet_path_sum_error(n_nodes: int) -> float:
    """Return the relative error of a float64 central or pendant length.

    A length sums at most ``n_nodes - 1`` nonnegative edge lengths of a
    tree, in any order, so it is within ``gamma_(n_nodes - 2)`` of the exact
    sum, relative to that sum.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 1.  Ref: higham2002accuracy (section 4.2, the
    backward form of the summation error).

    Parameters
    ----------
    n_nodes : int
        The node count of the tree.

    Returns
    -------
    float
    """
    return _qr_gamma(n_nodes - 2)


def quartet_path_sum_difference_error(n_nodes: int) -> float:
    """Return the relative difference of two float64 sums of the same edges.

    Each sum is within ``g = gamma_(n_nodes - 2)`` of the exact sum S, so
    two sums a and b differ by at most ``2 g S``, and
    ``S <= max(a, b) / (1 - g)``.  The bound is ``2 g / (1 - g)``, relative
    to ``max(a, b)``.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 1.

    Parameters
    ----------
    n_nodes : int
        The node count of the tree.

    Returns
    -------
    float
    """
    g = _qr_gamma(n_nodes - 2)
    return 2.0 * g / (1.0 - g)


def quartet_restriction_error(n_nodes: int) -> float:
    """Return the relative difference of a quartet length on a tree and on a
    restriction of it.

    A restriction merges each chain of edges into one edge, one rounding for
    each merge.  So each length on the restricted tree is a float64 sum of
    the same edge lengths as on the full tree, and no edge length takes part
    in more than ``n_nodes - 2`` roundings.  The bound is
    ``2 gamma_(n_nodes)``, relative to the length on the full tree.  It
    holds when ``n_nodes (n_nodes - 2) u <= 2`` and ``2 n_nodes u < 1``.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 1.

    Parameters
    ----------
    n_nodes : int
        The node count of the full tree.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``n_nodes (n_nodes - 2) u > 2`` or ``2 n_nodes u >= 1``, where the
        bound does not hold.
    """
    m = int(n_nodes)
    if m * (m - 2) * _QR_UNIT > 2.0 or 2 * m * _QR_UNIT >= 1.0:
        raise ValueError(f"a restriction of a tree of {m} nodes has no bound of this "
                         f"form: n (n - 2) u must be at most 2 and 2 n u below 1.")
    return 2.0 * _qr_gamma(n_nodes)


def quartet_scaled_length_error(n_quartets: int, path_edges: int) -> float:
    """Return delta, the relative error of a float64 scaled length.

    The scaled length is x_q = k c_q / s for a sample of N quartets, with
    central and pendant lengths of at most ``path_edges`` edges.  To first
    order, ``delta = gamma_(N - 1) + 2 gamma_(path_edges - 1) + 4u``.  With
    ``path_edges = 1`` the lengths are exact inputs.

    Derived in docs/theory/algebra/lin1991divergence-higham2002accuracy-
    quartet-mean-length-sensitivity.py, section 6b.

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    path_edges : int
        The largest number of edges that one central or pendant length adds.

    Returns
    -------
    float
    """
    return _qr_gamma(n_quartets - 1) + 2.0 * _qr_gamma(path_edges - 1) + 4.0 * _QR_UNIT


def quartet_rescaled_length_error(n_quartets: int, path_edges: int) -> float:
    """Return the relative error of a float64 scaled length of a tree whose
    edge lengths were each multiplied by a constant and rounded.

    Each rounded edge changes c_q and s by a relative u, so the bound is
    :func:`quartet_scaled_length_error` plus 2u.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 2.

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    path_edges : int
        The largest number of edges that one central or pendant length adds.

    Returns
    -------
    float
    """
    return quartet_scaled_length_error(n_quartets, path_edges) + 2.0 * _QR_UNIT


class QuartetDistributionError(NamedTuple):
    """The bounds of :func:`quartet_distribution_error`."""

    tree_type: float
    other_types: float
    total: float


def quartet_distribution_error() -> QuartetDistributionError:
    """Return the bounds on a float64 quartet distribution against its
    closed forms.

    The reference gives the type of the tree ``1 - 2 (e^-x / 3)`` and each
    other type ``e^-x / 3``.  The closed forms ``f = 1 - (2/3) e^-x`` and
    ``e^-x / 3``, evaluated in float64, are the comparison.

    Returns
    -------
    QuartetDistributionError
        ``tree_type``: the bound on the difference of the entry of the type
        of the tree from f, relative to f: ``(3u + 2 u_f) + 5u + 2 u_f``.
        ``other_types``: the bound on the difference of another entry from
        ``e^-x / 3``, relative to that value: ``2 (u_f + u)``.
        ``total``: the bound on the difference of the sum of the three
        entries from 1: ``3u + 2 u_f + 2 (u_f + u) / 3 + gamma_2``.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 3, from section 3d of docs/theory/algebra/
    endres2003metric-hellinger1909begrundung-quartet-reference-forms.py.
    """
    eta = 3.0 * _QR_UNIT + 2.0 * _QR_LIBRARY
    return QuartetDistributionError(
        eta + 5.0 * _QR_UNIT + 2.0 * _QR_LIBRARY,
        2.0 * (_QR_LIBRARY + _QR_UNIT),
        eta + 2.0 * (_QR_LIBRARY + _QR_UNIT) / 3.0 + _qr_gamma(2))


def quartet_distribution_difference_error(n_quartets: int, largest_x: float) -> float:
    """Return the absolute difference of two float64 quartet distributions
    from the same columns, whose sums for s differ only in their order.

    The sums for s differ by at most ``g = gamma_(N - 1)`` each, so the two
    scaled lengths differ by at most ``2 g x / (1 - g)`` from the sums.  An
    entry has slope at most ``(2/3) e^-x`` in x, and
    ``(2/3) x e^-x <= 2 / (3e)``.  The term ``4 (u_f + u)`` covers the
    other roundings of x and the evaluation of each distribution, each with
    its own exp.  u_f is HOST_EXP_ERROR, the error of the exp of each
    implementation.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 4.

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    largest_x : float
        The largest scaled length of the columns.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``largest_x`` is outside the domain of HOST_EXP_ERROR.
    """
    _qr_exp_domain(largest_x)
    g = _qr_gamma(n_quartets - 1)
    return 2.0 * g / (1.0 - g) * 2.0 / (3.0 * math.e) + 4.0 * (HOST_EXP_ERROR + _QR_UNIT)


def quartet_jsd_error(divergence: float) -> float:
    """Return the float64 error of one quartet divergence J, in bits, from
    given distributions.

    The bound is ``(3 / ln 2 + 8) u + 2 u_f + (u_f + u) J``.

    Derived in docs/theory/algebra/endres2003metric-hellinger1909begrundung-
    quartet-reference-forms.py, section 3c.

    Parameters
    ----------
    divergence : float
        J, the exact or the computed divergence.

    Returns
    -------
    float
    """
    return ((3.0 / math.log(2.0) + 8.0) * _QR_UNIT + 2.0 * _QR_LIBRARY
            + (_QR_LIBRARY + _QR_UNIT) * divergence)


def quartet_entropy_form_error() -> float:
    """Return the float64 error of the entropy form of a quartet divergence.

    The entropy form is ``H((p + q)/2) - (H(p) + H(q))/2`` with
    ``H(v) = -sum_k v_k log2 v_k`` over three types.  The bound is
    ``(2 u_f + 9u) log2 3 + u / ln 2``.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 5.

    Returns
    -------
    float
    """
    return (2.0 * _QR_LIBRARY + 9.0 * _QR_UNIT) * math.log2(3.0) + _QR_UNIT / math.log(2.0)


def quartet_uniform_divergence_bound(x: float) -> float:
    """Return B(x) = (2/3) log2 3 x + x^2 / (6 ln 2), a bound on the
    divergence of a quartet at scaled length x from the uniform distribution.

    Derived in docs/theory/algebra/lin1991divergence-higham2002accuracy-
    quartet-mean-length-sensitivity.py, section 7b.

    Parameters
    ----------
    x : float
        The scaled length, x >= 0.

    Returns
    -------
    float
    """
    return 2.0 / 3.0 * math.log2(3.0) * x + x * x / (6.0 * math.log(2.0))


def quartet_resolved_divergence_error() -> float:
    """Return the error of ``0.5 * log2(3.0) - 1.0 / 3.0`` in float64.

    The value is kappa, the divergence of a fully resolved quartet from the
    uniform distribution.  log2 3 adds u_f on a value of log2 3, halved.  The
    division 1/3 adds u on a value of 1/3, and the subtraction u on a value
    below 1/2.  The bound is ``(1/2) log2 3 u_f + u/3 + u/2``.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 6.

    Returns
    -------
    float
    """
    return 0.5 * math.log2(3.0) * _QR_LIBRARY + _QR_UNIT / 3.0 + _QR_UNIT / 2.0


def quartet_uniform_divergence_error(divergence: float) -> float:
    """Return the bound on the difference of a float64 divergence of a
    fully resolved distribution from the uniform one, and the float64 value
    of kappa.

    The divergence has the error of :func:`quartet_jsd_error`.  The uniform
    entries ``1/3`` carry a relative rounding u, which changes the
    divergence by at most u.  The value of kappa has the error of
    :func:`quartet_resolved_divergence_error`.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 6.

    Parameters
    ----------
    divergence : float
        The computed divergence.

    Returns
    -------
    float
    """
    return quartet_jsd_error(divergence) + _QR_UNIT + quartet_resolved_divergence_error()


def quartet_rate_term_error(h2: float) -> float:
    """Return the float64 error of the rate term H^2, from given s1 and s2.

    The bound is ``2u + 5u H^2``.

    Derived in docs/theory/algebra/endres2003metric-hellinger1909begrundung-
    quartet-reference-forms.py, section 3e.

    Parameters
    ----------
    h2 : float
        The exact or the computed H^2.

    Returns
    -------
    float
    """
    return 2.0 * _QR_UNIT + 5.0 * _QR_UNIT * h2


def quartet_rate_definition_form_error(h2: float) -> float:
    """Return the bound on the difference of the float64 rate term and the
    float64 value of its definition ``1 - 2 sqrt(s1 s2) / (s1 + s2)``.

    The bound is :func:`quartet_rate_term_error` plus ``3.5u + u H^2``.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 7.

    Parameters
    ----------
    h2 : float
        The computed H^2.

    Returns
    -------
    float
    """
    return quartet_rate_term_error(h2) + 3.5 * _QR_UNIT + _QR_UNIT * h2


def quartet_rate_sech_form_error(h2: float, ratio: float) -> float:
    """Return the bound on the difference of the float64 rate term and the
    float64 value of ``1 - 1 / cosh(ln(r) / 2)`` with ``r = s1 / s2``.

    The bound is :func:`quartet_rate_term_error` plus
    ``(u + u_f |ln r|) / 4 + u_f + 2u``.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 7.

    Parameters
    ----------
    h2 : float
        The computed H^2.
    ratio : float
        r = s1 / s2 as computed.

    Returns
    -------
    float
    """
    sech_error = (_QR_UNIT + _QR_LIBRARY * abs(math.log(ratio))) / 4.0 + _QR_LIBRARY + 2.0 * _QR_UNIT
    return quartet_rate_term_error(h2) + sech_error


def quartet_rate_mixture_error(rho: float, h2: float) -> float:
    """Return the bound on the difference of a float64 distance with a zero
    shape term and ``sqrt(rho H^2)`` evaluated in float64.

    Both sides evaluate H^2 of the same ratio, each within
    :func:`quartet_rate_term_error`, and multiply it by rho.  So the two
    squares differ by at most ``dd2 = rho (2 (2u + 5u H^2) + 2u H^2)``.
    Then ``|sqrt(a) - sqrt(b)| <= |a - b| / sqrt(b)``, and the two square
    roots add u each.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 8.

    Parameters
    ----------
    rho : float
        The weight of the rate term.
    h2 : float
        The computed H^2.

    Returns
    -------
    float
    """
    expected = math.sqrt(rho * h2)
    dd2 = rho * (2.0 * (2.0 * _QR_UNIT + 5.0 * _QR_UNIT * h2) + 2.0 * _QR_UNIT * h2)
    m = dd2 * (1.0 + _QR_UNIT) / expected
    return m + _QR_UNIT * (2.0 * expected / (1.0 - _QR_UNIT) + m)


def quartet_ratio_error(n_quartets: int, path_edges: int) -> float:
    """Return the relative error of a float64 ratio s_A / cbar_A of one
    anchor.

    The bound is ``2 gamma_(N - 1) + 2 gamma_(path_edges - 1) + 4u``.  With
    ``path_edges = 1`` the columns are exact inputs.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 9.

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    path_edges : int
        The largest number of edges that one central or pendant length adds.

    Returns
    -------
    float
    """
    return 2.0 * _qr_gamma(n_quartets - 1) + 2.0 * _qr_gamma(path_edges - 1) + 4.0 * _QR_UNIT


def quartet_geometric_mean_error(ratios) -> float:
    """Return the relative error of ``exp(fsum(log r_i) / n)`` in float64,
    for given ratios.

    The bound is ``(u_f + 2u) mean_i |ln r_i| + u_f``.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 9.

    Parameters
    ----------
    ratios : sequence of float
        The ratios r_i, each positive.

    Returns
    -------
    float
    """
    mean_abs_log = sum(abs(math.log(r)) for r in ratios) / len(ratios)
    return (_QR_LIBRARY + 2.0 * _QR_UNIT) * mean_abs_log + _QR_LIBRARY


def quartet_scale_constant_exact_sums_error(ratio: float) -> float:
    """Return the relative bound on the difference of the reference k_F of
    one anchor whose sums are exact, and ``x* ratio`` evaluated in float64
    from the same sums.

    Each side divides the sums and multiplies by x*, u each.  The reference
    adds the error of the geometric mean.  The bound is
    ``quartet_geometric_mean_error([ratio]) + 4u``.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 9.

    Parameters
    ----------
    ratio : float
        s_A / cbar_A.

    Returns
    -------
    float
    """
    return quartet_geometric_mean_error([ratio]) + 4.0 * _QR_UNIT


def quartet_scale_constant_exact_columns_error(n_quartets: int, ratio: float) -> float:
    """Return the relative bound on the difference of the reference k_F of
    one anchor and ``x* fl(ratio)``, with ratio the exact s_A / cbar_A of
    its float64 columns.

    The reference has the error of the ratio with exact columns and of the
    geometric mean.  The rounding of the exact ratio and the two products
    with x* add 3u.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 9.

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    ratio : float
        The exact ratio, rounded to float64.

    Returns
    -------
    float
    """
    return quartet_ratio_error(n_quartets, 1) + quartet_geometric_mean_error([ratio]) + 3.0 * _QR_UNIT


def quartet_scale_constant_rescaled_error(n_quartets: int, path_edges: int,
                                          ratio: float, n_anchors: int = 3) -> float:
    """Return the relative change of the float64 reference k_F when the edge
    lengths of one of its anchors are multiplied by a constant and rounded.

    The ratio of that anchor changes by at most two evaluations of
    :func:`quartet_ratio_error` and 2u.  A relative change e of one of n
    ratios changes the geometric mean by e / n to first order.  Each
    evaluation of the mean adds the error of the geometric mean, at
    ``mean |ln r| = ln(ratio)``, and u for the product with x*.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 9.

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    path_edges : int
        The largest number of edges that one central or pendant length adds.
    ratio : float
        k_F / x*, the geometric mean of the ratios, at least 1.
    n_anchors : int
        The number of anchors.

    Returns
    -------
    float
    """
    per_ratio = 2.0 * quartet_ratio_error(n_quartets, path_edges) + 2.0 * _QR_UNIT
    return per_ratio / n_anchors + 2.0 * (quartet_geometric_mean_error([ratio]) + _QR_UNIT)


def quartet_scale_constant_difference_error(n_quartets: int, path_edges: int,
                                            ratios) -> float:
    """Return the relative bound on the difference of two float64 values of
    k_F from the same anchors, computed by different implementations.

    Each value is within the error of its ratios, the error of the
    geometric mean and u for the product with x*, of the exact value.  The
    geometric mean of ratios with relative errors up to e has a relative
    error up to e to first order.  The bound is twice the sum, relative to
    the larger value.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 9.

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in each sample.
    path_edges : int
        The largest number of edges that one central or pendant length adds.
    ratios : sequence of float
        The ratios s_A / cbar_A of the anchors.

    Returns
    -------
    float
    """
    one = quartet_ratio_error(n_quartets, path_edges) + quartet_geometric_mean_error(ratios) + _QR_UNIT
    return 2.0 * one


def _qr_exp_domain(largest_x: float) -> None:
    """Refuse a scaled length outside the domain of HOST_EXP_ERROR."""
    if not 0.0 <= largest_x <= HOST_EXP_DOMAIN:
        raise ValueError(f"a scaled length of {largest_x} is outside the domain "
                         f"[0, {HOST_EXP_DOMAIN}] of HOST_EXP_ERROR.")


def _qr_distribution_errors() -> tuple:
    """Return ``(eta_c, eta_r)``: the relative error of each entry of a
    quartet distribution from the exact one, ``3u + 2 e_exp``, for the
    compiled kernels (numpy.exp) and the reference (math.exp).  Each exp has
    the error HOST_EXP_ERROR.  Section 10a of docs/theory/algebra/
    higham2002accuracy-quartet-reference-bounds.py."""
    return (3.0 * _QR_UNIT + 2.0 * HOST_EXP_ERROR, 3.0 * _QR_UNIT + 2.0 * HOST_EXP_ERROR)


def quartet_baseline_difference_error(n_terms: int, error: float, magnitude: float,
                                      largest_x: float) -> float:
    """Return the bound on the difference of the float64 unrelated baseline
    E0 of the compiled kernels and of the reference, from the same scaled
    lengths.

    Each implementation computes its own distributions, the compiled kernels
    with numpy.exp and the reference with math.exp, each within
    HOST_EXP_ERROR.  An entry of a distribution is then within
    ``eta = 3u + 2 e_exp`` of the exact entry, relative, and each divergence
    within ``2 eta`` of the divergence of the exact distributions.  Each
    divergence also has the error of its evaluation, whose mean over the
    terms is ``error``.  Each mean adds the sum of ``n_terms`` values and
    four roundings, relative to ``magnitude``.  The bound is
    ``2 error + 2 (eta_c + eta_r) + 2 (gamma_(n_terms - 1) + 4u) magnitude``,
    with ``eta_c`` for the compiled kernels and ``eta_r`` for the reference.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 10.

    Parameters
    ----------
    n_terms : int
        The number of terms of the mean, N^2.
    error : float
        The mean of (e(J_same) + 2 e(J_diff)) / 3 over the terms, with e the
        bound of :func:`quartet_jsd_error`.
    magnitude : float
        The larger of the two values of E0.
    largest_x : float
        The largest scaled length of the two trees.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``largest_x`` is outside the domain of HOST_EXP_ERROR.
    """
    _qr_exp_domain(largest_x)
    eta_c, eta_r = _qr_distribution_errors()
    return (2.0 * error + 2.0 * (eta_c + eta_r)
            + 2.0 * (_qr_gamma(n_terms - 1) + 4.0 * _QR_UNIT) * magnitude)


def quartet_floor_difference_error(n_quartets: int, n_taxa: int, abs_h1, abs_h2, contrast,
                                   v_pair: float, v_quartet: float, baseline: float,
                                   baseline_error: float, largest_x: float) -> tuple:
    """Return the bounds on the difference of the float64 quality floor of
    the compiled kernels and of the reference, from the same scaled lengths.

    The floor is ``sqrt((1 - delta) / delta) sqrt(V_pair + V_quartet) / E0``.
    Both implementations put each distinct resolved length in its own group.
    V_pair is ``c T`` with ``c = (9/8) / (m (m - 3))`` and
    ``T = 4 sum_ij G_ij^2``, ``G = H1 Delta H2'``.  The reference computes T
    from G.  The compiled kernels compute it as
    ``sum((Delta' M1 Delta) * M2)`` with the Gram matrices ``M = 2 H' H``.
    A1 and A2 hold the sums of the absolute values of the terms of H1 and
    H2, a and b are their row sums, and ``K = A1 |Delta| A2'``.  The
    rounding of both evaluations is in proportion to ``sum K^2``, which is
    larger than ``T / 4`` when the terms of H or of G cancel.

    The bound on the two values of V_pair is
    ``c (8 (e_c + e_r) a' K b + 4 W sum K^2) + 4u V_pair``, with
    ``W = 4 eta_hc + 2 gamma_P + gamma_(2 F1) + gamma_(F2^2) + 4 eta_hr
    + 2 gamma_(F1 + F2) + gamma_(P^2)``.  P is the number of pairs, and F1
    and F2 the numbers of groups.  ``e_c`` and ``e_r`` bound the error of
    an entry of Delta in the compiled kernels and in the reference, and
    ``eta_hc = gamma_(N-1) + 3.5u`` and ``eta_hr = 4.5u`` the error of an
    entry of H relative to A, with the rounding of its terms.  The
    bound on the two values of V_quartet and the bound of
    :func:`quartet_baseline_difference_error` on E0 carry to the floor with
    eight roundings.  Each exp is within HOST_EXP_ERROR, and both
    implementations evaluate ``sqrt((1 - delta) / delta)`` in the same
    float64 operations.

    Derived in docs/theory/algebra/higham2002accuracy-quartet-reference-
    bounds.py, section 11.

    Parameters
    ----------
    n_quartets : int
        N, the number of quartets in the sample.
    n_taxa : int
        m, the number of taxa of the relabeling.
    abs_h1, abs_h2 : np.ndarray
        A1 and A2: for each pair of taxa that a resolved quartet holds and
        each length group, the sum of the absolute values of the terms of H.
        Shapes (P, F1) and (P, F2).
    contrast : np.ndarray
        Delta, shape (F1, F2).
    v_pair, v_quartet : float
        V_pair and V_quartet.
    baseline : float
        E0.
    baseline_error : float
        The error of the divergences of E0, as
        :func:`quartet_baseline_difference_error` takes it.
    largest_x : float
        The largest scaled length of the two trees.

    Returns
    -------
    tuple
        ``(relative, v_pair_bound)``: the bound on the difference of the two
        floors relative to the floor, and the bound on the difference of the
        two values of V_pair.

    Raises
    ------
    ValueError
        If ``largest_x`` is outside the domain of HOST_EXP_ERROR.
    """
    _qr_exp_domain(largest_x)
    u = _QR_UNIT
    n = int(n_quartets)
    a1 = np.asarray(abs_h1, dtype=np.float64)
    a2 = np.asarray(abs_h2, dtype=np.float64)
    c_abs = np.abs(np.asarray(contrast, dtype=np.float64))
    n_pairs, f1 = a1.shape
    f2 = a2.shape[1]
    eta_c, eta_r = _qr_distribution_errors()
    jsd_one = quartet_jsd_error(1.0)
    # Each divergence of one implementation, from the exact distributions
    # (section 10b), and an entry of Delta = J_diff - J_same (section 11c).
    d_c = jsd_one + 2.0 * eta_c
    d_r = jsd_one + 2.0 * eta_r
    e_c = 2.0 * d_c + u
    e_r = 2.0 * d_r + u
    # An entry of H, relative to A (section 11b).
    eta_hc = _qr_gamma(n - 1) + 3.5 * u
    eta_hr = 4.5 * u
    k_mag = a1 @ c_abs @ a2.T
    cross = float(a1.sum(axis=1) @ k_mag @ a2.sum(axis=1))
    square = float(np.sum(k_mag * k_mag))
    scale = 9.0 / 8.0 / (n_taxa * (n_taxa - 3))
    w = (4.0 * eta_hc + 2.0 * _qr_gamma(n_pairs) + _qr_gamma(2 * f1) + _qr_gamma(f2 * f2)
         + 4.0 * eta_hr + 2.0 * _qr_gamma(f1 + f2) + _qr_gamma(n_pairs * n_pairs))
    d_pair = scale * (8.0 * (e_c + e_r) * cross + 4.0 * w * square) + 4.0 * u * v_pair
    # V_quartet (section 11g).
    d_quartet = ((4.0 * d_c + 4.0 * d_r + 6.0 * _qr_gamma(n + 4)) / n
                 + 2.0 * _qr_gamma(n + 1) * v_quartet)
    e0_bound = quartet_baseline_difference_error(n * n, baseline_error, baseline, largest_x)
    v = v_pair + v_quartet
    relative = (d_pair + d_quartet) / (2.0 * v) + e0_bound / baseline + 8.0 * u
    return relative, d_pair


# -- two readings of the chart quality and the misfit -----------------------------
#
# Each reading computes the triangle quality Q, or the misfit of a gene on a
# chart, from its own anchor distances, with the float64 operations of
# hifuku.anchor_triangle and hifuku.charts._chart_misfit in their order.  The
# functions below evaluate the same operations on enclosures: each value is an
# interval [lo, hi] that holds every float64 value the operation can give at
# every input in the intervals of its operands.  Derived in
# docs/theory/algebra/higham2002accuracy-chart-quality-misfit-enclosure.py.

class _UndecidedBranch(ValueError):
    """The program takes a branch on a comparison that the enclosure decides
    both ways, so the readings can take different branches."""


def _outward(lo: float, hi: float, rel: float = UNIT_ROUNDOFF["float64"]) -> tuple:
    """The enclosure of the rounded results of an operation, from its endpoints
    computed in float64.  Section 1 of the derivation: each computed endpoint
    r is within ``rel`` of the exact endpoint e, every result at an input in
    the operand enclosures is within ``rel`` of an exact value in [e_lo, e_hi],
    and r - 2 rel |r| / (1 - rel) is at most e - rel |e|.  Two steps of
    nextafter cover the rounding of the widening itself."""
    widen = 2.0 * rel / (1.0 - rel) * (1.0 + 4.0 * UNIT_ROUNDOFF["float64"])
    lo = math.nextafter(lo - widen * abs(lo), -math.inf, steps=2)
    hi = math.nextafter(hi + widen * abs(hi), math.inf, steps=2)
    return lo, hi


def _box(value: float, bound: float = 0.0) -> tuple:
    """The enclosure of the inputs within ``bound`` of ``value``."""
    value, bound = float(value), float(bound)
    if bound == 0.0:
        return value, value
    return (math.nextafter(value - bound, -math.inf),
            math.nextafter(value + bound, math.inf))


def _e_add(a, b):
    return _outward(a[0] + b[0], a[1] + b[1])


def _e_sub(a, b):
    return _outward(a[0] - b[1], a[1] - b[0])


def _e_mul(a, b):
    products = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return _outward(min(products), max(products))


def _e_square(a):
    """``x * x`` of one value: the same input in both factors."""
    lo, hi = a
    if lo >= 0.0:
        return _outward(lo * lo, hi * hi)
    if hi <= 0.0:
        return _outward(hi * hi, lo * lo)
    return _outward(0.0, max(lo * lo, hi * hi))


def _e_div(a, b, step: str):
    if b[0] <= 0.0 <= b[1]:
        raise _UndecidedBranch(f"the divisor of {step} can be zero")
    quotients = (a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1])
    return _outward(min(quotients), max(quotients))


def _e_sqrt(a):
    """The square root of a nonnegative enclosure.  A computed square root is
    nonnegative, so the lower end stays at 0 or above."""
    lo, hi = _outward(math.sqrt(a[0]), math.sqrt(a[1]), ARITHMETIC_ERROR["float64"]["sqrt"])
    return max(lo, 0.0), hi


def _e_abs(a):
    lo, hi = a
    if lo >= 0.0:
        return a
    if hi <= 0.0:
        return -hi, -lo
    return 0.0, max(-lo, hi)


def _e_clamp(a):
    """``max(x, 0)``, an exact operation."""
    return max(a[0], 0.0), max(a[1], 0.0)


def _e_hull(*enclosures):
    return min(e[0] for e in enclosures), max(e[1] for e in enclosures)


def _e_embedding(d12, d13, d23):
    """The vertex P3 = (x3, y3) of :func:`hifuku.anchor_triangle.embed_anchor_triangle`,
    or None when no reading embeds the three distances."""
    if d12[0] <= 0.0:
        raise _UndecidedBranch("the anchor distance d12 can be zero, where the "
                               "embedding refuses the triangle")
    x3 = _e_div(_e_sub(_e_add(_e_square(d12), _e_square(d13)), _e_square(d23)),
                _e_mul((2.0, 2.0), d12), "the embedding")
    radicand = _e_sub(_e_square(d13), _e_square(x3))
    if radicand[1] < 0.0:
        return None
    if radicand[0] < 0.0:
        raise _UndecidedBranch("the embedding of the anchor triangle is decided "
                               "both ways: the distances admit a triangle and "
                               "distances within their bounds do not")
    return x3, _e_sqrt(radicand)


def _e_eigenvalues(d12, x3, y3):
    """``(lambda_min, lambda_max)`` of
    :func:`hifuku.anchor_triangle.triangle_quality` for the vertices (0, 0),
    (d12, 0) and (x3, y3): the covariance as that function forms it, and the
    rotation of :func:`hifuku.substitution.jacobi_eigh` on a 2x2 matrix.
    Section 2 of the derivation."""
    zero = (0.0, 0.0)
    third = (3.0, 3.0)
    xs, ys = (zero, d12, x3), (zero, zero, y3)
    cx = _e_div(_e_add(_e_add(xs[0], xs[1]), xs[2]), third, "the centroid")
    cy = _e_div(_e_add(_e_add(ys[0], ys[1]), ys[2]), third, "the centroid")
    dx = [_e_sub(x, cx) for x in xs]
    dy = [_e_sub(y, cy) for y in ys]
    sxx = _e_div(_e_add(_e_add(_e_square(dx[0]), _e_square(dx[1])), _e_square(dx[2])),
                 third, "the covariance")
    sxy = _e_div(_e_add(_e_add(_e_mul(dx[0], dy[0]), _e_mul(dx[1], dy[1])),
                        _e_mul(dx[2], dy[2])), third, "the covariance")
    syy = _e_div(_e_add(_e_add(_e_square(dy[0]), _e_square(dy[1])), _e_square(dy[2])),
                 third, "the covariance")
    if sxy[0] == sxy[1] == 0.0:
        rotations = [(sxx, syy)]
    elif sxy[0] <= 0.0 <= sxy[1]:
        raise _UndecidedBranch("the off-diagonal covariance can be zero, where "
                               "the eigensolver makes no rotation")
    else:
        g = _e_mul((100.0, 100.0), _e_abs(sxy))
        h = _e_sub(syy, sxx)
        size = _e_abs(h)
        if g[0] > size[1] * 2.0 ** -52:
            # abs(h) + g != abs(h): the rotation from theta.
            theta = _e_div(_e_mul((0.5, 0.5), h), sxy, "the rotation")
            parts = []
            if theta[1] >= 0.0:
                parts.append(((max(theta[0], 0.0), theta[1]), 1.0))
            if theta[0] < 0.0:
                parts.append(((theta[0], min(theta[1], 0.0)), -1.0))
            ts = []
            for part, sign in parts:
                t = _e_div((1.0, 1.0),
                           _e_add(_e_abs(part), _e_sqrt(_e_add((1.0, 1.0), _e_square(part)))),
                           "the rotation")
                ts.append(t if sign > 0.0 else (-t[1], -t[0]))
        elif g[1] < size[0] * 2.0 ** -54:
            # abs(h) + g == abs(h): t = a_pq / h.
            ts = [_e_div(sxy, h, "the rotation")]
        else:
            raise _UndecidedBranch("the eigensolver's test abs(h) + g == abs(h) "
                                   "is decided both ways")
        rotations = []
        for t in ts:
            turn = _e_mul(t, sxy)
            rotations.append((_e_sub(sxx, turn), _e_add(syy, turn)))
    lows, highs = [], []
    for d0, d1 in rotations:
        lows.append((min(d0[0], d1[0]), min(d0[1], d1[1])))
        highs.append((max(d0[0], d1[0]), max(d0[1], d1[1])))
    return _e_hull(*lows), _e_hull(*highs)


def _e_quality(d12, d13, d23):
    """The enclosure of Q, or None when no reading embeds the triangle."""
    vertex = _e_embedding(d12, d13, d23)
    if vertex is None:
        return None
    lam_min, lam_max = _e_eigenvalues(d12, *vertex)
    if lam_max[0] <= 0.0:
        raise _UndecidedBranch("the larger eigenvalue can be zero, where Q is refused")
    return _e_div(lam_min, lam_max, "Q")


def _e_residual(d12, x3, y3, squares):
    """The enclosure of z of
    :func:`hifuku.anchor_triangle.barycentric_from_squared` for the vertices
    (0, 0), (d12, 0) and (x3, y3) and the squared distances ``squares``, with
    the constants of :func:`hifuku.anchor_triangle.trilateration_arrays`."""
    zero = (0.0, 0.0)
    two = (2.0, 2.0)
    a = _e_mul(two, _e_sub(d12, zero))
    b = _e_mul(two, _e_sub(zero, zero))
    c = _e_mul(two, _e_sub(x3, zero))
    d = _e_mul(two, _e_sub(y3, zero))
    det = _e_sub(_e_mul(a, d), _e_mul(b, c))
    if det[0] <= 0.0 <= det[1]:
        raise _UndecidedBranch("the trilateration matrix can be singular")
    inverse = [_e_div(d, det, "the inverse"), _e_div((-b[1], -b[0]), det, "the inverse"),
               _e_div((-c[1], -c[0]), det, "the inverse"), _e_div(a, det, "the inverse")]
    norm1 = _e_add(_e_square(zero), _e_square(zero))
    offset = [_e_sub(_e_add(_e_square(d12), _e_square(zero)), norm1),
              _e_sub(_e_add(_e_square(x3), _e_square(y3)), norm1)]
    s1, s2, s3 = squares
    rhs0 = _e_sub(offset[0], _e_sub(s2, s1))
    rhs1 = _e_sub(offset[1], _e_sub(s3, s1))
    xu = _e_add(_e_mul(inverse[0], rhs0), _e_mul(inverse[1], rhs1))
    xv = _e_add(_e_mul(inverse[2], rhs0), _e_mul(inverse[3], rhs1))
    du, dv = _e_sub(xu, zero), _e_sub(xv, zero)
    neg_c = _e_sub(s1, _e_add(_e_square(du), _e_square(dv)))
    return _e_sqrt(_e_clamp(neg_c))


def _e_misfit(anchor, gene, gene_values):
    """The enclosure of the misfit of ``hifuku.charts._chart_misfit``, or None
    when no reading embeds the anchor triangle."""
    vertex = _e_embedding(*anchor)
    if vertex is None:
        return None
    x3, y3 = vertex
    lam_min, lam_max = _e_eigenvalues(anchor[0], x3, y3)
    anisotropy = _e_abs(_e_sub(_e_sqrt(_e_clamp(lam_max)), _e_sqrt(_e_clamp(lam_min))))
    residuals = []
    if any(float(v) == 0.0 for v in gene_values):
        # A distance of zero is the distance of an anchor to itself, which
        # every reading computes as zero, and the place is the vertex.
        residuals.append((0.0, 0.0))
    else:
        if any(g[0] <= 0.0 for g in gene):
            residuals.append((0.0, 0.0))
        residuals.append(_e_residual(anchor[0], x3, y3, [_e_square(g) for g in gene]))
    out = []
    for z in residuals:
        lo = math.hypot(z[0], anisotropy[0])
        hi = math.hypot(z[1], anisotropy[1])
        out.append(_outward(lo, hi, HOST_HYPOT_ERROR))
    lo, hi = _e_hull(*out)
    return max(lo, 0.0), hi


def _bound_from_enclosure(value: float, enclosure, quantity: str) -> float:
    value = float(value)
    if enclosure is None:
        if math.isnan(value):
            return 0.0
        raise ValueError(f"the {quantity} {value} is outside its enclosure: no "
                         f"reading forms the anchor triangle")
    lo, hi = enclosure
    if not lo <= value <= hi:
        raise ValueError(f"the {quantity} {value} is outside its enclosure "
                         f"[{lo}, {hi}], so it is not the value of the program "
                         f"that the enclosure follows")
    return max(hi - value, value - lo)


def chart_quality_error(quality: float, distances, bounds) -> float:
    """Return a bound on the difference of two readings of the triangle quality Q.

    A reading computes Q of three anchor distances (d12, d13, d23) with
    :func:`hifuku.anchor_triangle.triple_quality`: the embedding, the
    covariance of the three vertices, the 2x2 rotation of the Jacobi
    eigensolver and the ratio of the eigenvalues, each a fixed sequence of
    float64 operations.  The first reading gives ``quality`` from
    ``distances``.  The second reading takes distances that are each within
    its entry of ``bounds`` of the first reading's.  The function evaluates
    the same operations on intervals, with each result widened by the
    rounding of model (2.4), and so encloses every value that the second
    reading can give.  The bound is the larger distance from ``quality`` to
    an end of the enclosure.

    The enclosure is rigorous under model (2.4) with no underflow.  It can be
    wide for a thin triangle, because the interval evaluation does not use
    the correlation of the operands.

    Derived in
    docs/theory/algebra/higham2002accuracy-chart-quality-misfit-enclosure.py,
    sections 1 to 3.  Ref: higham2002accuracy (model (2.4)).

    Parameters
    ----------
    quality : float
        Q from the first reading, NaN where it forms no triangle.
    distances : sequence of float
        d12, d13 and d23 of the first reading.
    bounds : sequence of float
        A bound on the difference of each distance between the two readings.

    Returns
    -------
    float
        0 when no distance within the bounds forms a triangle, so that both
        readings give NaN.

    Raises
    ------
    ValueError
        If the program takes a branch that the enclosure decides both ways,
        for example a triangle that forms at the first reading's distances
        and fails at distances within the bounds, or if ``quality`` is not
        in the enclosure, which means that the enclosure does not follow the
        program.
    """
    boxes = [_box(d, b) for d, b in zip(distances, bounds)]
    return _bound_from_enclosure(quality, _e_quality(*boxes), "quality")


def quartet_misfit_error(misfit: float, anchor_distances, anchor_bounds,
                         gene_distances, gene_bounds) -> float:
    """Return a bound on the difference of two readings of the misfit of a gene on a chart.

    A reading computes the misfit of :func:`hifuku.charts._chart_misfit` from
    six distances on the placement sample of the gene: the anchor distances
    d12, d13 and d23, and the distances s1, s2 and s3 from the gene to the
    three anchors.  It embeds the anchors, places the gene with
    :func:`hifuku.anchor_triangle.barycentric_from_squared` and computes
    ``hypot(|z|, sqrt(lambda_max) - sqrt(lambda_min))`` with the eigenvalues
    of :func:`hifuku.anchor_triangle.triangle_quality`.  The first reading
    gives ``misfit``.  The second reading takes distances that are each
    within its entry of the bounds of the first reading's.  The function
    encloses every value of the second reading by interval evaluation of the
    same operations, as :func:`chart_quality_error` does, and returns the
    larger distance from ``misfit`` to an end of the enclosure.

    A gene distance of zero is the distance of an anchor to itself.  Every
    reading computes it as zero, and puts the gene at the vertex with z = 0.
    A gene distance that is not zero but whose bound reaches zero gives the
    hull of the two branches.  The hypot of each reading is within
    ``HOST_HYPOT_ERROR``, which is an assumption.

    Derived in
    docs/theory/algebra/higham2002accuracy-chart-quality-misfit-enclosure.py,
    sections 1 to 4.  Ref: higham2002accuracy (model (2.4)).

    Parameters
    ----------
    misfit : float
        The misfit from the first reading.
    anchor_distances, anchor_bounds : sequence of float
        d12, d13 and d23 of the first reading, and a bound on the difference
        of each between the two readings.
    gene_distances, gene_bounds : sequence of float
        s1, s2 and s3 of the first reading, and a bound on the difference of
        each between the two readings.

    Returns
    -------
    float
        0 when no distance within the bounds forms the anchor triangle, so
        that both readings give NaN.

    Raises
    ------
    ValueError
        For the reasons of :func:`chart_quality_error`, or if the
        trilateration matrix can be singular.
    """
    anchor = [_box(d, b) for d, b in zip(anchor_distances, anchor_bounds)]
    gene = [_box(s, b) for s, b in zip(gene_distances, gene_bounds)]
    return _bound_from_enclosure(misfit, _e_misfit(anchor, gene, gene_distances), "misfit")


# -- host float64 readings of stored trees and chart positions ------------------
#
# Each function below bounds one float64 reading on the host against the exact
# value of the same formula.  Two readings, for example on two platforms,
# differ by at most the sum of their two bounds.  The bounds hold for any order
# of summation, so they cover numpy and BLAS builds that add in different
# orders.  All are derived in
# docs/theory/algebra/higham2002accuracy-venna2001neighborhood-record-measure-rounding.py.

_U64 = UNIT_ROUNDOFF["float64"]


def split_coordinate_error(n_lengths: int) -> float:
    """Return a bound on the relative error of one split coordinate.

    :func:`hifuku.ordination.split_coordinates` multiplies the split lengths
    of a tree by ``sqrt((1 - w) / 2) / |l|``.  It adds the squared lengths
    with the Python ``sum``.  This sum adds in order on Python 3.11, and by
    compensated summation on Python 3.12 and later.  The bound holds for
    both.  Each coordinate of the length block is the exact value times a
    factor within the bound of 1.  The coordinates of the indicator block
    are the same constant on each platform, and have no error.

    Derived in section 2 of the derivation.
    Ref: higham2002accuracy (model (2.4); Lemma 3.1; (4.4); (4.10)).

    Parameters
    ----------
    n_lengths : int
        The number of split lengths of the tree, or an upper bound on it.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``n_lengths`` is less than 1, or if the compensated sum of that
        many terms has no bound of this form.
    """
    n = int(n_lengths)
    if n < 1:
        raise ValueError(f"a split coordinate needs one length at least, not {n}")
    if n * n * _U64 > COMPENSATED_SUM_LIMIT:
        raise ValueError(f"a compensated sum of {n} terms is past the length at "
                         f"which its rounding bound holds")
    u = _U64
    sigma = max(gamma_bound(n - 1, u), COMPENSATED_SUM_TERM * u)
    high = (1 + u) ** 2 / ((1 - u) * math.sqrt((1 - u) * (1 - sigma))) - 1
    low = 1 - (1 - u) ** 2 / ((1 + u) * math.sqrt((1 + u) * (1 + sigma)))
    return max(high, low)


def _largest_row_norm(P) -> float:
    """An upper bound on the exact norm of the largest row of the readings
    ``P``, from their computed norms.  Section 3 of the derivation."""
    norms = np.sqrt(np.einsum("ij,ij->i", P, P))
    return float(norms.max()) / (1.0 - gamma_bound(P.shape[1] + 1, _U64))


def coordinate_distance_error(P, coordinate_error: float = 0.0,
                              row_error: float = 0.0) -> float:
    """Return a bound on the error of a distance between two rows of ``P``.

    The distance is ``sqrt(sum_i (a_i - b_i)^2)`` in float64, with the sum
    in any order, as :func:`numpy.linalg.norm` and ``numpy.einsum`` compute
    it.  The bound is on the difference from the exact distance of the
    exact rows.  It holds for each pair of rows.

    Derived in section 3 of the derivation.
    Ref: higham2002accuracy (model (2.4); Lemma 3.1; Lemma 3.3; (4.4)).

    Parameters
    ----------
    P : numpy.ndarray
        ``(n, W)`` readings of the coordinates.
    coordinate_error : float
        A bound on the relative error of each reading, for example from
        :func:`split_coordinate_error`.
    row_error : float
        A bound on the norm of an absolute error of each row, in addition to
        the relative error.

    Returns
    -------
    float
    """
    P = np.asarray(P, dtype=np.float64)
    reading = _largest_row_norm(P)
    radius = (reading + row_error) / (1.0 - coordinate_error)
    perturbation = 2.0 * (coordinate_error * radius + row_error)
    return perturbation + gamma_bound(P.shape[1] + 3, _U64) * 2.0 * reading


def gram_squared_distance_error(P, coordinate_error: float = 0.0) -> float:
    """Return a bound on the error of a squared distance by the Gram form.

    :func:`hifuku.fidelity._squared_distances` centers the rows of ``P`` on
    their column means and forms ``|a|^2 + |b|^2 - 2 a.b`` in float64.  The
    form can cancel.  Thus the bound is absolute, in terms of the row
    norms, and not relative to the result.  It is on the difference from
    the exact squared distance of the exact rows.  It holds for each pair.

    Derived in section 4 of the derivation.
    Ref: higham2002accuracy (model (2.4); Lemma 3.1; (3.5); (4.4)).

    Parameters
    ----------
    P : numpy.ndarray
        ``(n, W)`` readings of the coordinates, before centering.
    coordinate_error : float
        A bound on the relative error of each reading.

    Returns
    -------
    float
    """
    P = np.asarray(P, dtype=np.float64)
    u = _U64
    n, width = P.shape
    reading = _largest_row_norm(P)
    radius = reading / (1.0 - coordinate_error)
    centered = reading * (2.0 + gamma_bound(n, u) * math.sqrt(n))
    g = gamma_bound(width + 2, u) + u + (1.0 + u) * gamma_bound(width, u)
    delta = 2.0 * coordinate_error * radius + 2.0 * u * centered
    return delta * (4.0 * radius + delta) + 2.0 * g * (centered * (1.0 + u)) ** 2


def spread_error(P, spread: float, coordinate_error: float = 0.0) -> float:
    """Return a bound on the error of the spread of the rows of ``P``.

    The spread is the sum of the squared distances of the rows from their
    centroid, as :func:`hifuku.fidelity._spread` computes it: the column
    means, the centered rows, and one sum of their squares in any order.
    The bound is on the difference from the exact spread of the exact rows.

    Derived in section 5 of the derivation.
    Ref: higham2002accuracy (model (2.4); Lemma 3.1; (4.4)).

    Parameters
    ----------
    P : numpy.ndarray
        ``(n, W)`` readings of the coordinates.
    spread : float
        A reading of the spread.
    coordinate_error : float
        A bound on the relative error of each reading.

    Returns
    -------
    float
    """
    P = np.asarray(P, dtype=np.float64)
    u = _U64
    n, width = P.shape
    g = gamma_bound(n * width + 2, u)
    mean_term = n * width * (gamma_bound(n, u) * float(np.abs(P).max())) ** 2
    upper = float(spread) / (1.0 - g)
    frobenius = float(np.linalg.norm(P)) / (1.0 - gamma_bound(n * width + 1, u))
    e_f = coordinate_error * frobenius / (1.0 - coordinate_error)
    return g * upper + mean_term * (1.0 + g) + e_f * (2.0 * math.sqrt(upper) + e_f)


def root_error(squared_error: float, lower: float, upper: float) -> float:
    """Return a bound on the error of a float64 square root of a reading.

    The reading x' is within ``squared_error`` of the exact x.  The exact
    root lies in [``lower``, ``upper``], and ``lower`` is above 0.  The
    bound is on the difference of the computed root of x' from the exact
    root of x.

    Derived in section 6 of the derivation.
    Ref: higham2002accuracy (model (2.4)).

    Raises
    ------
    ValueError
        If ``lower`` is not above 0.
    """
    if not lower > 0.0:
        raise ValueError(f"the root needs a lower bound above 0, not {lower}")
    shift = squared_error / lower
    return shift + _U64 * (upper + shift)


def order_statistic_error(element_error: float, scale: float) -> float:
    """Return a bound on the error of a median or a linear quantile.

    Each reading of the values is within ``element_error`` of its exact
    value, and each value has a magnitude of ``scale`` at most.  Then each
    order statistic of the readings is within ``element_error`` of the
    exact order statistic.  :func:`numpy.median` and the linear method of
    :func:`numpy.quantile` interpolate between two order statistics.  The
    bound is on the difference from the exact interpolation of the exact
    values, with the same interpolation weight.

    Derived in section 7 of the derivation.
    Ref: higham2002accuracy (model (2.4); Lemma 3.1).
    """
    return element_error + 3.0 * gamma_bound(3, _U64) * (scale + element_error)


def ratio_error(a: float, a_error: float, b: float, b_error: float) -> float:
    """Return a bound on the error of a float64 ratio of two readings.

    The readings ``a`` and ``b`` are within ``a_error`` and ``b_error`` of
    the exact values A and B.  The bound is on the difference of the
    computed a / b from A / B.

    Derived in section 8 of the derivation.
    Ref: higham2002accuracy (model (2.4)).

    Raises
    ------
    ValueError
        If ``b`` is not above ``b_error``.
    """
    if not b > b_error:
        raise ValueError(f"the denominator {b} is not above its error {b_error}")
    return (abs(a) * b_error / ((b - b_error) * b) + a_error / (b - b_error)
            + _U64 * abs(a) / b)


def tree_length_error(n_edges: int, distance_error: float, length: float) -> float:
    """Return a bound on the error of the length of a spanning tree.

    The length is the float64 sum of ``n_edges`` computed distances, in any
    order.  Each computed distance is within ``distance_error`` of the
    exact distance.  The bound holds for the length of given edges.  It
    also holds for the length of a minimum spanning tree of the computed
    distances, against the exact minimum.

    Derived in sections 3 and 9 of the derivation.
    Ref: higham2002accuracy (Lemma 3.1; (4.4)).

    Parameters
    ----------
    n_edges : int
        The number of edges.
    distance_error : float
        A bound on the error of each computed distance.
    length : float
        A reading of the length.

    Returns
    -------
    float
    """
    g = gamma_bound(max(int(n_edges) - 1, 0), _U64)
    return n_edges * distance_error + g * float(length) / (1.0 - g)


def addition_error(a_error: float, b_error: float, total: float) -> float:
    """Return a bound on the error of a float64 sum of two readings.

    The readings are within ``a_error`` and ``b_error`` of the exact
    values, and ``total`` is the computed sum.

    Derived in section 10 of the derivation.
    Ref: higham2002accuracy (model (2.5)).
    """
    return a_error + b_error + _U64 * abs(total)


def product_reading_error(factor_error: float) -> float:
    """Return a bound on the relative difference of two readings of k q.

    Each reading rounds the product of its own k and of one quotient q that
    both readings compute alike.  The two k agree within ``factor_error``
    relative.  The bound is on the difference of the two products, relative
    to the first.

    Derived in section 10 of the derivation.
    Ref: higham2002accuracy (model (2.4)).
    """
    u = _U64
    return (1.0 + factor_error) * (1.0 + u) / (1.0 - u) - 1.0


def neighborhood_measure_error(measure: float) -> float:
    """Return a bound on the rounding error of a trustworthiness or a
    continuity.

    :func:`hifuku.fidelity.chart_fidelity` computes each measure as
    ``1 - c n mean(p)`` in float64, with integer penalties p and
    ``c = 2 / (n k (2 n - 3 k - 1))``.  The sum of the integer penalties is
    exact.  The bound is on the difference from ``1 - c n P / m``, with the
    exact c and the exact sum P of the m penalties.

    Derived in section 11 of the derivation.
    Ref: higham2002accuracy (model (2.4); Lemma 3.1);
    venna2001neighborhood (equations 1 and 2).

    Parameters
    ----------
    measure : float
        A reading of the measure.

    Returns
    -------
    float
    """
    u = _U64
    t = float(measure)
    return (gamma_bound(4, u) * (1.0 + u) * abs(1.0 - t) + u * abs(t)) / (1.0 - gamma_bound(5, u))
