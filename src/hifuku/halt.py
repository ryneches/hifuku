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
interpolation.  The rebuilt list is exact when ``N`` is at most the quantile
count, and only approximate above it.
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
    spaced ranks, which reproduces the original sorted values exactly when
    ``N`` does not exceed the quantile count.
    """
    n = int(row[2])
    if n == 0:
        return np.zeros(0)
    quantiles = row[4:4 + LANDSCAPE_QUANTILES]
    ranks = np.linspace(0.0, 1.0, n)
    return np.interp(ranks, _LEVELS, quantiles)


def band_distance(now, then, alpha: float) -> float:
    """The smallest ``eps`` for which ``now`` stays within the band of ``then``.

    ``K`` is ``floor(alpha * N_now)`` elites.  Rank ``r`` of ``now``, counted
    from the best elite down, pairs with rank ``r - K`` of ``then``.  The
    band holds when every rank of ``now`` beyond ``K`` gained at most ``eps``
    over its paired rank.  The result is infinite when ``then`` is too short
    to pair with every such rank.  Otherwise the result is the largest such
    gain, floored at zero.
    """
    return _band(_values(now)[::-1], _values(then)[::-1], alpha)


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


def gain_ratio(rows, i_now: int, i_half: int, i_quarter: int) -> float:
    """How the latest volume gain compares with the one before it.

    ``A1`` is the volume gained, above the current floor, between the
    checkpoint at half the depth and the checkpoint under evaluation.  ``A0``
    is the gain, above the same floor, between the checkpoint at a quarter
    of the depth and the one at half.  A steady rate of discovery gives a
    ratio near one.  A slowing rate gives one below it.  The ratio is zero
    when both gains are zero, and infinite when only the earlier gain is.
    """
    return _ratio(_values(rows[i_now]), _values(rows[i_half]),
                  _values(rows[i_quarter]), rows[i_now][0])


def _ratio(now: np.ndarray, half: np.ndarray, quarter: np.ndarray,
           floor: float) -> float:
    """:func:`gain_ratio` of three ascending value lists, above ``floor``."""
    a1 = _volume(now, floor) - _volume(half, floor)
    a0 = _volume(half, floor) - _volume(quarter, floor)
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


def evaluate(record, settings) -> pl.DataFrame:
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
    """
    history, landscape = _aligned(record)
    n = len(landscape)
    if n < 4:
        return pl.DataFrame(schema=_EVALUATE_SCHEMA)
    settings = [tuple(float(x) for x in s) for s in settings]
    alphas = sorted({alpha for _eps, alpha, _r in settings})
    values = [_values(row) for row in landscape]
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
        gr = _ratio(values[i], values[h], values[q], landscape[i][0])
        bands = {alpha: _band(values[i][::-1], values[h][::-1], alpha)
                 for alpha in alphas}
        for eps_share, alpha, r_star in settings:
            bd = bands[alpha]
            halt = bool(bd <= eps_share * margin and gr <= r_star)
            rows.append((i, float(v), float(margin), eps_share, alpha,
                         r_star, bd, gr, halt))
    return pl.DataFrame(rows, orient="row", schema=_EVALUATE_SCHEMA)


def yardstick(record, continuation, eps: float, alpha: float) -> list:
    """Whether ``continuation`` bears out each halt point of ``record``.

    ``continuation`` is a record that continues ``record``.  It is a later
    leg, or a forced-full run carried past where the present rule would
    stop.  For each checkpoint of ``record`` at variation count ``v``, this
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
