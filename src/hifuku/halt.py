"""Offline evaluation of candidate halt rules against recorded landscapes.

A survey halts during the run, from the trailing-window rates of
:func:`hifuku.driver.windowed_rates`.  This module does not change that rule.
It reads the landscape rows a survey already recorded, through
:func:`hifuku.landscape.landscape_row`.  It scores a grid of alternative
settings against those rows, so a reader can judge a candidate rule from
stored data, before the rule ever runs.

The scoring rests on two identities.  Both are derived with no measured
number, in ``docs/theory/algebra/strahler1952hypsometry-band.py``.  The
volume above a floor is the sum of elite log-likelihood above that floor.
The one-sided band condition compares a later archive's hypsometric curve
with an earlier one, after a rank shift of ``K = floor(alpha * N)``.  The
later curve stays within ``eps`` of the earlier one exactly when every rank
beyond ``K`` gained at most ``eps`` over the rank ``K`` places back in the
earlier archive.

A landscape row holds twenty-one quantiles of elite log-likelihood above its
own floor, not the elites themselves.  :func:`_values` rebuilds an
approximate sorted list of ``N`` elites from those quantiles, by linear
interpolation.  The rebuilt list is exact when every rank falls on a quantile
level, which holds when ``N - 1`` divides the number of intervals between the
levels.  Otherwise it is approximate.

The rule can weight the parts of the curve.  Plot a curve as log-likelihood
against the niches at or above it.  Between two checkpoints the curve moves up
and to the right, and the rule reads that shift.  A weight array holds one
weight per quantile level.  Each position of the later curve takes the weight
interpolated at its level, and the shift at that position is scaled by its
weight.  With unit weights the rule is unchanged, and lowering a weight only
relaxes it.  Both statements are derived in
``docs/theory/algebra/strahler1952hypsometry-weighted.py``.  With no weights,
every function here takes its unweighted path.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from hifuku.constants import LANDSCAPE_QUANTILES

#: Quantile levels a landscape row stores, ascending.
_LEVELS = np.linspace(0.0, 1.0, LANDSCAPE_QUANTILES)


def _values(row) -> np.ndarray:
    """An ascending, approximately sorted list of the elites a row summarizes.

    The row holds ``N`` at column 2 and, from column 4, the elite
    log-likelihoods above the row's floor at twenty-one evenly spaced
    quantile levels.  This interpolates those quantiles at ``N`` evenly
    spaced ranks.  It reproduces the original sorted values exactly when
    every rank falls on a quantile level.
    """
    n = int(row[2])
    if n == 0:
        return np.zeros(0)
    quantiles = row[4:4 + LANDSCAPE_QUANTILES]
    ranks = np.linspace(0.0, 1.0, n)
    return np.interp(ranks, _LEVELS, quantiles)


def _position_weights(n: int, weights: np.ndarray) -> np.ndarray:
    """The weight of each position of a curve of ``n`` elites, best first.

    Each position sits at the quantile level of its elite, as :func:`_values`
    places it.  So the last weight belongs to the best elite, and the first
    to the elite nearest the floor.  Between levels, the weights are
    interpolated linearly.
    """
    if n == 0:
        return np.zeros(0)
    return np.interp(np.linspace(0.0, 1.0, n), _LEVELS, weights)[::-1]


def _checked_weights(weights) -> np.ndarray | None:
    """``weights`` as an array of one weight per quantile level, or None.

    A weight must be finite and not negative.
    """
    if weights is None:
        return None
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (LANDSCAPE_QUANTILES,):
        raise ValueError(f"weights holds {weights.size} values; the landscape "
                         f"stores {LANDSCAPE_QUANTILES} quantile levels")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("every weight must be finite and not negative")
    return weights


def band_distance(now, then, alpha: float, weights=None) -> float:
    """The smallest ``eps`` for which ``now`` stays within the band of ``then``.

    ``K`` is ``floor(alpha * N_now)`` elites.  Rank ``r`` of ``now``, counted
    from the best elite down, pairs with rank ``r - K`` of ``then``.  The
    band holds when every rank of ``now`` beyond ``K`` gained at most ``eps``
    over its paired rank.  The result is infinite when ``then`` is too short
    to pair with every such rank.  Otherwise the result is the largest such
    gain, floored at zero.

    With ``weights``, each shift is scaled by the weight of its position on
    ``now``, as :func:`_weighted_band` describes.
    """
    weights = _checked_weights(weights)
    now_vals, then_vals = _values(now)[::-1], _values(then)[::-1]
    if weights is None:
        return _band(now_vals, then_vals, alpha)
    return _weighted_band(now_vals, _position_weights(len(now_vals), weights),
                          then_vals, alpha, float(now[0]))


def _band(now_vals: np.ndarray, then_vals: np.ndarray, alpha: float) -> float:
    """:func:`band_distance` of two value lists, each sorted best first."""
    n_now, n_then = len(now_vals), len(then_vals)
    k = int(np.floor(alpha * n_now))
    if n_now - k > n_then:
        return float("inf")
    if k >= n_now:
        return 0.0
    gains = now_vals[k:] - then_vals[:n_now - k]
    return max(0.0, float(np.max(gains)))


def _weighted_band(now_vals: np.ndarray, now_w: np.ndarray,
                   then_vals: np.ndarray, alpha: float, floor: float) -> float:
    """The band of two curves, with each shift scaled by its weight.

    The value arrays are sorted best first, and ``now_w`` holds the weight of
    each position of ``now``.  The rightward shift is the sum of the weights
    of the positions of ``now`` past the end of ``then``.  The band is
    infinite when that shift exceeds ``alpha`` times the length of ``now``.
    Otherwise position ``r`` of ``now`` past ``K = floor(alpha * N_now)``
    rises over position ``r - K`` of ``then``, or over ``floor`` past the end
    of ``then``.  The band is the largest weighted rise, floored at zero.
    """
    n_now, n_then = len(now_vals), len(then_vals)
    if float(np.sum(now_w[n_then:])) > alpha * n_now:
        return float("inf")
    k = int(np.floor(alpha * n_now))
    if k >= n_now:
        return 0.0
    paired = np.full(n_now - k, floor)
    reach = min(n_then, n_now - k)
    paired[:reach] = then_vals[:reach]
    rises = now_w[k:] * (now_vals[k:] - paired)
    return max(0.0, float(np.max(rises)))


def volume_above(row, floor: float) -> float:
    """The sum of elite log-likelihood above ``floor``, read from ``row``.

    ``row[3]`` holds this same sum for the row's own floor, computed from the
    elites directly rather than from the interpolated quantiles here.  So
    when ``floor`` equals the row's own floor, this matches ``row[3]`` within
    one quantile spacing times ``N``.
    """
    return _volume(_values(row), floor)


def _volume(values: np.ndarray, floor: float) -> float:
    """:func:`volume_above` of an ascending value list."""
    return float(np.sum(np.maximum(values - floor, 0.0)))


def _area(later: np.ndarray, later_w: np.ndarray, earlier: np.ndarray,
          floor: float, edge_weight: float) -> float:
    """The weighted shift between two curves, each sorted best first.

    Both curves are read above ``floor``.  A value below it counts as
    ``floor``, and past its last position a curve is ``floor``.  Position
    ``x`` of ``later`` carries the weight ``later_w[x]``.  A position past
    the end of ``later`` carries ``edge_weight``, the weight at the floor.
    With unit weights, the result is the gain in volume above ``floor``.
    """
    span = max(len(later), len(earlier))
    upper = np.full(span, floor)
    upper[:len(later)] = np.maximum(later, floor)
    lower = np.full(span, floor)
    lower[:len(earlier)] = np.maximum(earlier, floor)
    weight = np.full(span, edge_weight)
    weight[:len(later_w)] = later_w
    return float(np.sum(weight * (upper - lower)))


def gain_ratio(rows, i_now: int, i_half: int, i_quarter: int,
               weights=None) -> float:
    """How the latest volume gain compares with the one before it.

    ``A1`` is the volume gained, above the current floor, between the
    checkpoint at half the depth and the checkpoint under evaluation.  ``A0``
    is the gain, above the same floor, between the checkpoint at a quarter
    of the depth and the one at half.  A steady rate of discovery gives a
    ratio near one.  A slowing rate gives one below it.  The ratio is zero
    when both gains are zero, and infinite when only the earlier gain is.
    With ``weights``, each gain is the weighted shift between its two curves,
    weighted along the later one, as :func:`_area` describes.
    """
    weights = _checked_weights(weights)
    floor = rows[i_now][0]
    now, half, quarter = (_values(rows[i])
                          for i in (i_now, i_half, i_quarter))
    if weights is None:
        return _ratio(now, half, quarter, floor)
    return _weighted_ratio(now[::-1], half[::-1], quarter[::-1], floor,
                           weights)


def _weighted_ratio(now: np.ndarray, half: np.ndarray, quarter: np.ndarray,
                    floor: float, weights: np.ndarray) -> float:
    """:func:`gain_ratio` of three best-first value lists, with ``weights``."""
    a1 = _area(now, _position_weights(len(now), weights), half, floor,
               weights[0])
    a0 = _area(half, _position_weights(len(half), weights), quarter, floor,
               weights[0])
    return _ratio_of(a1, a0)


def _ratio(now: np.ndarray, half: np.ndarray, quarter: np.ndarray,
           floor: float) -> float:
    """:func:`gain_ratio` of three ascending value lists, above ``floor``."""
    a1 = _volume(now, floor) - _volume(half, floor)
    a0 = _volume(half, floor) - _volume(quarter, floor)
    return _ratio_of(a1, a0)


def _ratio_of(a1: float, a0: float) -> float:
    """``a1 / a0``, zero when both are zero, infinite when only ``a0`` is."""
    if a0 == 0.0 and a1 == 0.0:
        return 0.0
    if a0 == 0.0:
        return float("inf")
    return a1 / a0


def _aligned(record):
    """``record``'s history and landscape, trimmed to the same row count.

    A child resumed from a schema-11 parent holds fewer landscape rows than
    history rows: the missing rows are the ones its parent made before the
    landscape was recorded.  Alignment takes the last ``len(landscape)``
    history rows, which are the checkpoints the landscape does cover.
    """
    landscape = record.landscape
    history = np.asarray(record.history)
    if landscape is None or len(landscape) == 0:
        return history[:0], np.zeros((0, 0))
    landscape = np.asarray(landscape)
    history = history[-len(landscape):]
    return history, landscape


def _nearest(variations: np.ndarray, target: float) -> int:
    """The index whose variation count is closest to ``target``."""
    return int(np.argmin(np.abs(variations - target)))


def _nearest_before(variations: np.ndarray, target: float, limit: int):
    """The index below ``limit`` whose variation count is nearest ``target``.

    Only indices strictly below ``limit`` are candidates.  This returns
    ``None`` when ``limit`` is zero, so that there is no such index.  It also
    returns ``None`` when ``target`` is below the first variation count.  The
    rows then do not cover ``target``, and the nearest row can be far from it.
    """
    if limit <= 0 or target < variations[0]:
        return None
    return int(np.argmin(np.abs(variations[:limit] - target)))


#: Columns of the table :func:`evaluate` returns.
_EVALUATE_SCHEMA = {
    "checkpoint": pl.Int64, "variations": pl.Float64, "margin": pl.Float64,
    "eps_share": pl.Float64, "alpha": pl.Float64, "r_star": pl.Float64,
    "band_distance": pl.Float64, "gain_ratio": pl.Float64, "halt": pl.Boolean,
}


def evaluate(record, settings, weights=None) -> pl.DataFrame:
    """Score a grid of halt settings against every checkpoint of ``record``.

    ``settings`` is an iterable of ``(eps_share, alpha, r_star)`` triples.
    The gain ratio needs a checkpoint, the one at half its depth, and the one
    at a quarter.  A record with fewer than four checkpoints gives an empty
    table.

    For each checkpoint, the half checkpoint is the one, among those
    strictly earlier, nearest half its variation count.  The quarter
    checkpoint is the one, among those strictly earlier than the half
    checkpoint, nearest a quarter of the variation count.  A checkpoint
    without such a half or quarter is undecided.  Its ``band_distance`` and
    ``gain_ratio`` are NaN, and its ``halt`` is ``None``, for every setting.
    This keeps an early checkpoint from pairing with itself, which would
    read as a trivial halt.

    A checkpoint is also undecided when half or a quarter of its variation
    count is below that of the first landscape row.  This occurs in a
    record that continues a record with no landscape.  The nearest row is
    then far from the half or the quarter.

    For a checkpoint with both, the checkpoint's margin is its best
    log-likelihood above its floor.  The rule halts when the band distance
    from the half checkpoint is at most ``eps_share`` of that margin.  The
    gain ratio must also be at most ``r_star``.

    The gain ratio depends on the checkpoint only, and the band distance on
    the checkpoint and ``alpha`` only.  So each is computed once per
    checkpoint, from values rebuilt once per row, and every setting reads
    them.

    ``weights``, one per quantile level, scale the shift between two curves
    position by position, in both the band and the gain ratio.  See
    :data:`hifuku.constants.HALT_REPLAY_QUANTILE_WEIGHTS`.  The margin and the
    choice of the half and quarter checkpoints do not depend on them.
    """
    weights = _checked_weights(weights)
    history, landscape = _aligned(record)
    n = len(landscape)
    if n < 4:
        return pl.DataFrame(schema=_EVALUATE_SCHEMA)
    settings = [tuple(float(x) for x in s) for s in settings]
    alphas = sorted({alpha for _eps, alpha, _r in settings})
    values = [_values(row) for row in landscape]
    best_first = [v[::-1] for v in values]
    position_w = (None if weights is None
                  else [_position_weights(len(v), weights) for v in values])
    variations = history[:, 0]
    rows = []
    for i in range(n):
        v = variations[i]
        h = _nearest_before(variations, v / 2.0, i)
        q = _nearest_before(variations, v / 4.0, h) if h is not None else None
        margin = landscape[i][1] - landscape[i][0]
        if h is None or q is None:
            for eps_share, alpha, r_star in settings:
                rows.append((i, float(v), float(margin), eps_share, alpha,
                             r_star, float("nan"), float("nan"), None))
            continue
        floor = landscape[i][0]
        if position_w is None:
            gr = _ratio(values[i], values[h], values[q], floor)
            bands = {alpha: _band(best_first[i], best_first[h], alpha)
                     for alpha in alphas}
        else:
            gr = _ratio_of(
                _area(best_first[i], position_w[i], best_first[h], floor,
                      weights[0]),
                _area(best_first[h], position_w[h], best_first[q], floor,
                      weights[0]))
            bands = {alpha: _weighted_band(best_first[i], position_w[i],
                                           best_first[h], alpha, floor)
                     for alpha in alphas}
        for eps_share, alpha, r_star in settings:
            bd = bands[alpha]
            halt = bool(bd <= eps_share * margin and gr <= r_star)
            rows.append((i, float(v), float(margin), eps_share, alpha,
                         r_star, bd, gr, halt))
    return pl.DataFrame(rows, orient="row", schema=_EVALUATE_SCHEMA)


def first_halt(record, setting, weights=None, allowed=None):
    """The first checkpoint of ``record`` at which the rule halts, or None.

    ``setting`` is one ``(eps_share, alpha, r_star)`` triple, and
    ``weights`` are as :func:`evaluate` takes them.  ``allowed``, one boolean
    per checkpoint, limits the halt to the checkpoints where it is true: for
    example, the checkpoints where the rate rule is met.  The verdict at a
    checkpoint is the one :func:`evaluate` gives.  The checkpoints are
    visited in order, and the search stops at the first halt, so it costs
    far less than a whole table when the halt comes early.
    """
    weights = _checked_weights(weights)
    history, landscape = _aligned(record)
    n = len(landscape)
    if n < 4:
        return None
    eps_share, alpha, r_star = (float(x) for x in setting)
    variations = history[:, 0]
    cache = {}

    def rebuilt(j):
        if j not in cache:
            best_first = _values(landscape[j])[::-1]
            cache[j] = (best_first, None if weights is None
                        else _position_weights(len(best_first), weights))
        return cache[j]

    for i in range(n):
        if allowed is not None and not allowed[i]:
            continue
        v = variations[i]
        h = _nearest_before(variations, v / 2.0, i)
        q = _nearest_before(variations, v / 4.0, h) if h is not None else None
        if h is None or q is None:
            continue
        floor = landscape[i][0]
        margin = landscape[i][1] - floor
        (now, now_w), (half, half_w), (quarter, _w) = (rebuilt(i), rebuilt(h),
                                                       rebuilt(q))
        if weights is None:
            bd = _band(now, half, alpha)
            gr = _ratio(now[::-1], half[::-1], quarter[::-1], floor)
        else:
            bd = _weighted_band(now, now_w, half, alpha, floor)
            gr = _ratio_of(_area(now, now_w, half, floor, weights[0]),
                           _area(half, half_w, quarter, floor, weights[0]))
        if bd <= eps_share * margin and gr <= r_star:
            return i
    return None


def yardstick(record, continuation, eps: float, alpha: float) -> list:
    """Whether ``continuation`` bears out each halt point of ``record``.

    ``continuation`` is a record that continues ``record``.  It is a later
    segment, or a run with the halt off, carried past where the rate rule
    would stop.  The yardstick takes no weights: it judges every weighting of
    a rule at the same precision.  For each checkpoint of ``record`` at
    variation count ``v``, this
    finds the row of ``continuation`` nearest ``4 * v`` by variation count.
    It then asks whether that row stays within the band of the checkpoint's
    own row, at the given ``eps`` and ``alpha``.

    The result is a list with one entry per checkpoint of ``record``.  Each
    entry is ``True`` when the band holds, and ``False`` when it does not.
    An entry is ``None`` when ``continuation`` has not reached ``4 * v``.
    That case is undecided, not a failure of the band.
    """
    history, landscape = _aligned(record)
    cont_history, cont_landscape = _aligned(continuation)
    if len(cont_landscape) == 0:
        return [None] * len(landscape)
    cont_variations = cont_history[:, 0]
    reach = float(np.max(cont_variations))
    verdicts = []
    for i in range(len(landscape)):
        target = 4.0 * history[i, 0]
        if reach < target:
            verdicts.append(None)
            continue
        j = _nearest(cont_variations, target)
        bd = band_distance(cont_landscape[j], landscape[i], alpha)
        verdicts.append(bool(bd <= eps))
    return verdicts
