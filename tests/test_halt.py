"""Tests for the offline halt evaluation (:mod:`hifuku.halt`).

Every row here is hand-built with :func:`hifuku.landscape.landscape_row`, so
the quantities the identities predict are known before the function under
test runs.  The identities themselves are derived, with no measured number,
in ``docs/theory/algebra/strahler1952hypsometry-band.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from hifuku.constants import LANDSCAPE_QUANTILES, LANDSCAPE_WIDTH
from hifuku.halt import band_distance, evaluate, gain_ratio, volume_above, \
    yardstick


def _row(floor, values):
    """A landscape row whose quantiles are those of ``values``."""
    from hifuku.landscape import landscape_row
    ij = np.stack([np.arange(len(values)), np.zeros(len(values), int)], axis=1)
    return landscape_row(ij, np.asarray(values, float), floor)


@dataclass
class _Record:
    """The two arrays :mod:`hifuku.halt` reads from a survey record."""

    history: np.ndarray
    landscape: np.ndarray = None


def test_band_distance_is_the_largest_rank_gain():
    then = _row(-10.0, [-9.0, -6.0, -3.0])
    now = _row(-10.0, [-8.0, -6.0, -1.0])
    assert band_distance(now, then, alpha=0.0) == pytest.approx(2.0)


def test_growth_beyond_alpha_makes_the_band_infinite():
    then = _row(-10.0, [-5.0] * 10)
    now = _row(-10.0, [-5.0] * 20)
    assert band_distance(now, then, alpha=0.1) == np.inf
    assert np.isfinite(band_distance(now, then, alpha=0.6))


def test_volume_above_a_higher_floor_counts_only_what_is_above_it():
    row = _row(-10.0, [-9.0, -6.0, -3.0])
    assert volume_above(row, -10.0) == pytest.approx(row[3])
    assert volume_above(row, -5.0) == pytest.approx(2.0, abs=0.2)


def test_the_gain_ratio_is_one_for_steady_and_below_one_for_slowing():
    steady = [_row(-20.0, [-10.0 + s]) for s in (0, 1, 2)]
    slowing = [_row(-20.0, [-10.0 + s]) for s in (0, 2, 3)]
    assert gain_ratio(steady, 2, 1, 0) == pytest.approx(1.0, abs=0.05)
    assert gain_ratio(slowing, 2, 1, 0) < 1.0


# ---- evaluate ----

def _settled_rows(n_checkpoints, floor=-20.0, n_elites=5):
    """Checkpoints whose elites stop changing: a converged archive."""
    values = [-10.0 + 0.1 * k for k in range(n_elites)]
    return [_row(floor, values) for _ in range(n_checkpoints)]


def _growing_rows(sizes, floor=-20.0):
    """Checkpoints whose elite count keeps growing: a still-exploring archive."""
    return [_row(floor, [-10.0 + 0.2 * i for i in range(n)]) for n in sizes]


def test_evaluate_gives_no_rows_under_four_checkpoints():
    record = _Record(history=np.zeros((2, 5)), landscape=_settled_rows(2))
    out = evaluate(record, [(0.1, 0.1, 1.0)])
    assert out.height == 0


def test_evaluate_halts_once_the_archive_has_settled():
    variations = np.array([100.0, 200.0, 400.0, 800.0])
    history = np.zeros((4, 5))
    history[:, 0] = variations
    record = _Record(history=history, landscape=_settled_rows(4))
    out = evaluate(record, [(0.1, 0.1, 1.0)])
    last = out.filter(out["checkpoint"] == 3)
    assert last["halt"].to_list() == [True]


def test_evaluate_does_not_halt_while_the_archive_keeps_growing():
    variations = np.array([100.0, 200.0, 400.0, 800.0])
    history = np.zeros((4, 5))
    history[:, 0] = variations
    record = _Record(history=history, landscape=_growing_rows([2, 6, 14, 30]))
    out = evaluate(record, [(0.1, 0.1, 1.0)])
    last = out.filter(out["checkpoint"] == 3)
    assert last["halt"].to_list() == [False]


def test_evaluate_is_undecided_without_a_strictly_earlier_half_and_quarter():
    variations = np.array([100.0, 200.0, 400.0, 800.0])
    history = np.zeros((4, 5))
    history[:, 0] = variations
    record = _Record(history=history, landscape=_settled_rows(4))
    out = evaluate(record, [(0.1, 0.1, 1.0)])

    # Checkpoint 0 has no strictly earlier row at all, and checkpoint 1's
    # only earlier row (checkpoint 0) leaves no row earlier still for the
    # quarter. Both are undecided rather than compared against themselves.
    early = out.filter(out["checkpoint"].is_in([0, 1]))
    assert early["halt"].to_list() == [None, None]
    assert all(np.isnan(x) for x in early["band_distance"].to_list())
    assert all(np.isnan(x) for x in early["gain_ratio"].to_list())

    # Checkpoint 2 is the first with a distinct, strictly earlier half
    # (checkpoint 1) and quarter (checkpoint 0), so it is decided.
    decided = out.filter(out["checkpoint"] == 2)
    assert decided["halt"].to_list() == [True]
    assert np.isfinite(decided["band_distance"].to_list()[0])
    assert np.isfinite(decided["gain_ratio"].to_list()[0])


def test_evaluate_aligns_a_shorter_landscape_to_the_last_history_rows():
    variations = np.array([0.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    history = np.zeros((6, 5))
    history[:, 0] = variations
    record = _Record(history=history, landscape=_settled_rows(4))
    out = evaluate(record, [(0.1, 0.1, 1.0)])
    assert sorted(out["checkpoint"].unique().to_list()) == [0, 1, 2, 3]
    assert out.height == 4


def test_evaluate_is_undecided_when_a_quarter_falls_before_the_landscape():
    # A child of a schema-11 parent: the parent made the history rows at 0,
    # 1000 and 2000 variations, and recorded no landscape for them.
    variations = np.array([0.0, 1000.0, 2000.0,
                           3000.0, 4000.0, 5000.0, 8000.0, 16000.0, 32000.0])
    history = np.zeros((len(variations), 5))
    history[:, 0] = variations
    record = _Record(history=history, landscape=_settled_rows(6))
    out = evaluate(record, [(0.1, 0.1, 1.0)])

    # Checkpoint 3 is at 8000.  Its half, 4000, is recorded, but its quarter,
    # 2000, falls before the first landscape row at 3000.  It is undecided,
    # and does not pair with the row at 3000.
    early = out.filter(out["checkpoint"] == 3)
    assert early["halt"].to_list() == [None]
    assert np.isnan(early["band_distance"].to_list()[0])
    assert np.isnan(early["gain_ratio"].to_list()[0])

    # Checkpoints 4 and 5 find their half and quarter among recorded rows.
    decided = out.filter(out["checkpoint"].is_in([4, 5]))
    assert decided["halt"].to_list() == [True, True]


# ---- yardstick ----

def test_yardstick_true_when_the_continuation_stays_in_band():
    history = np.zeros((1, 5))
    history[:, 0] = [100.0]
    record = _Record(history=history, landscape=_settled_rows(1))

    cont_history = np.zeros((4, 5))
    cont_history[:, 0] = [100.0, 200.0, 300.0, 400.0]
    continuation = _Record(history=cont_history, landscape=_settled_rows(4))

    verdicts = yardstick(record, continuation, eps=0.0, alpha=0.1)
    assert verdicts == [True]


def test_yardstick_false_when_the_continuation_grows_past_the_band():
    history = np.zeros((1, 5))
    history[:, 0] = [100.0]
    record = _Record(history=history, landscape=_settled_rows(1))

    cont_history = np.zeros((2, 5))
    cont_history[:, 0] = [100.0, 400.0]
    continuation = _Record(
        history=cont_history,
        landscape=[_settled_rows(1)[0], _growing_rows([30])[0]])

    verdicts = yardstick(record, continuation, eps=0.0, alpha=0.1)
    assert verdicts == [False]


def test_yardstick_is_undecided_when_the_continuation_falls_short():
    history = np.zeros((1, 5))
    history[:, 0] = [200.0]
    record = _Record(history=history, landscape=_settled_rows(1))

    cont_history = np.zeros((3, 5))
    cont_history[:, 0] = [100.0, 200.0, 300.0]
    continuation = _Record(history=cont_history, landscape=_settled_rows(3))

    verdicts = yardstick(record, continuation, eps=0.0, alpha=0.1)
    assert verdicts == [None]


# ---- agreement with a reference evaluation ----
#
# The reference below computes every quantity again for every pair of
# checkpoint and setting.  It is kept here, apart from the module, so that the
# module can compute each quantity once and must still give the same table.

def _reference_values(row):
    n = int(row[2])
    if n == 0:
        return np.zeros(0)
    levels = np.linspace(0.0, 1.0, LANDSCAPE_QUANTILES)
    return np.interp(np.linspace(0.0, 1.0, n), levels,
                     row[4:4 + LANDSCAPE_QUANTILES])


def _reference_band(now, then, alpha):
    now_vals = _reference_values(now)[::-1]
    then_vals = _reference_values(then)[::-1]
    k = int(np.floor(alpha * len(now_vals)))
    if len(now_vals) - k > len(then_vals):
        return float("inf")
    return max([0.0] + [now_vals[r] - then_vals[r - k]
                        for r in range(k, len(now_vals))])


def _reference_volume(row, floor):
    return float(np.sum(np.maximum(_reference_values(row) - floor, 0.0)))


def _reference_ratio(rows, i, h, q):
    floor = rows[i][0]
    a1 = _reference_volume(rows[i], floor) - _reference_volume(rows[h], floor)
    a0 = _reference_volume(rows[h], floor) - _reference_volume(rows[q], floor)
    if a0 == 0.0 and a1 == 0.0:
        return 0.0
    if a0 == 0.0:
        return float("inf")
    return a1 / a0


def _reference_before(variations, target, limit):
    if limit <= 0 or target < variations[0]:
        return None
    return int(np.argmin(np.abs(variations[:limit] - target)))


def _reference_evaluate(record, settings):
    import polars as pl
    from hifuku.halt import _EVALUATE_SCHEMA
    history = np.asarray(record.history)[-len(record.landscape):]
    landscape = np.asarray(record.landscape)
    variations = history[:, 0]
    rows = []
    for i in range(len(landscape)):
        v = variations[i]
        h = _reference_before(variations, v / 2.0, i)
        q = _reference_before(variations, v / 4.0, h) if h is not None else None
        margin = landscape[i][1] - landscape[i][0]
        for eps_share, alpha, r_star in settings:
            if h is None or q is None:
                bd, gr, halt = float("nan"), float("nan"), None
            else:
                bd = _reference_band(landscape[i], landscape[h], alpha)
                gr = _reference_ratio(landscape, i, h, q)
                halt = bool(bd <= eps_share * margin and gr <= r_star)
            rows.append((i, float(v), float(margin), float(eps_share),
                         float(alpha), float(r_star), bd, gr, halt))
    return pl.DataFrame(rows, orient="row", schema=_EVALUATE_SCHEMA)


def _random_record(rng, n_checkpoints):
    """A survey record whose archive grows, stalls and improves at random.

    The archive sizes cross the quantile count, so that some rows are exact
    and some interpolated.  Elite values repeat, so that ties occur.  Now and
    then a row has no elite above its floor.
    """
    elites = list(rng.choice([-30.0, -25.0, -20.0], size=3))
    landscape, variations = [], []
    v = 0.0
    for c in range(n_checkpoints):
        v += float(rng.integers(1, 4)) * 100.0
        grow = int(rng.choice([0, 0, 1, 3, 12]))
        elites += list(np.round(rng.normal(-25.0, 5.0, size=grow), 1))
        if rng.random() < 0.3:
            k = int(rng.integers(len(elites)))
            elites[k] += float(rng.choice([0.5, 2.0, 10.0]))
        values = np.asarray(elites)
        floor = float(values.max()) - 15.0
        if rng.random() < 0.05:
            floor = float(values.max()) + 1.0
        landscape.append(_row(floor, values))
        variations.append(v)
    history = np.zeros((n_checkpoints, 5))
    history[:, 0] = variations
    return _Record(history=history, landscape=np.asarray(landscape))


_GRID = [(e, a, r) for e in (0.05, 0.1, 0.2) for a in (0.0, 0.03, 0.1, 0.2)
         for r in (0.5, 0.75, 1.0, np.inf)]


@pytest.mark.parametrize("seed", range(12))
def test_evaluate_matches_the_reference_on_random_records(seed):
    from polars.testing import assert_frame_equal
    record = _random_record(np.random.default_rng(seed), 40)
    assert_frame_equal(evaluate(record, _GRID),
                       _reference_evaluate(record, _GRID), check_exact=True)


@pytest.mark.parametrize("seed", range(6))
def test_yardstick_matches_the_reference_band_on_random_records(seed):
    record = _random_record(np.random.default_rng(100 + seed), 40)
    variations = np.asarray(record.history)[:, 0]
    for alpha in (0.03, 0.1, 0.2):
        expected = []
        for i in range(len(variations)):
            if variations[-1] < 4.0 * variations[i]:
                expected.append(None)
                continue
            j = int(np.argmin(np.abs(variations - 4.0 * variations[i])))
            expected.append(bool(_reference_band(
                record.landscape[j], record.landscape[i], alpha) <= 3.0))
        assert yardstick(record, record, eps=3.0, alpha=alpha) == expected


# ---- quantile weights ----

_UNIT = np.ones(LANDSCAPE_QUANTILES)


@pytest.mark.parametrize("seed", range(12))
def test_unit_weights_give_the_unweighted_table(seed):
    from polars.testing import assert_frame_equal
    record = _random_record(np.random.default_rng(200 + seed), 40)
    weighted = evaluate(record, _GRID, weights=_UNIT)
    plain = evaluate(record, _GRID)
    # The band and every verdict agree exactly.  The gain ratio sums the same
    # shifts in another order, so it agrees to rounding.
    assert_frame_equal(weighted.drop("gain_ratio"), plain.drop("gain_ratio"),
                       check_exact=True)
    assert np.allclose(weighted["gain_ratio"].to_numpy(),
                       plain["gain_ratio"].to_numpy(), rtol=1e-12,
                       equal_nan=True)


def _shift_band(now_vals, now_w, then_vals, alpha, floor):
    """The weighted band, written out from its definition position by position."""
    n_now, n_then = len(now_vals), len(then_vals)
    if sum(now_w[x] for x in range(n_then, n_now)) > alpha * n_now:
        return float("inf")
    k = int(np.floor(alpha * n_now))
    rises = [now_w[r] * (now_vals[r] - (then_vals[r - k] if r - k < n_then
                                         else floor))
             for r in range(k, n_now)]
    return max([0.0] + rises)


def _best_first(row):
    n = int(row[2])
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, LANDSCAPE_QUANTILES),
                     row[4:4 + LANDSCAPE_QUANTILES])[::-1]


@pytest.mark.parametrize("seed", range(20))
def test_the_weighted_band_scales_each_shift_by_its_position(seed):
    from hifuku.halt import _position_weights
    rng = np.random.default_rng(300 + seed)
    weights = np.round(rng.uniform(0.0, 1.0, LANDSCAPE_QUANTILES), 1)
    then = _row(-30.0, rng.integers(-25, -5, size=rng.integers(1, 15)))
    now = _row(-30.0, rng.integers(-25, -2, size=rng.integers(1, 15)))
    for alpha in (0.0, 0.1, 0.3):
        expected = _shift_band(_best_first(now),
                               _position_weights(int(now[2]), weights),
                               _best_first(then), alpha, float(now[0]))
        assert band_distance(now, then, alpha, weights=weights) == \
            pytest.approx(expected, abs=1e-9)


def test_the_last_weight_belongs_to_the_best_elite():
    from hifuku.halt import _position_weights
    weights = np.linspace(0.0, 1.0, LANDSCAPE_QUANTILES)
    w = _position_weights(5, weights)
    assert w[0] == 1.0 and w[-1] == 0.0


def test_the_unit_weight_area_is_the_volume_gain():
    from hifuku.halt import _area
    earlier = _row(-20.0, [-12.0, -9.0, -6.0])
    later = _row(-20.0, [-15.0, -11.0, -8.0, -5.0, -1.0])
    floor = -18.0
    area = _area(_best_first(later), np.ones(5), _best_first(earlier), floor,
                 1.0)
    assert area == pytest.approx(volume_above(later, floor)
                                 - volume_above(earlier, floor))


def test_zero_weight_at_the_floor_ignores_growth_there():
    then = _row(-20.0, [-10.0, -9.0, -8.0, -7.0, -6.0])
    now = _row(-20.0, [-19.9, -10.0, -9.0, -8.0, -7.0, -6.0])
    weights = np.ones(LANDSCAPE_QUANTILES)
    weights[0] = 0.0
    assert band_distance(now, then, alpha=0.0) == np.inf
    assert np.isfinite(band_distance(now, then, alpha=0.0, weights=weights))


@pytest.mark.parametrize("seed", range(16))
def test_first_halt_is_the_first_halt_in_the_table(seed):
    from hifuku.halt import first_halt
    rng = np.random.default_rng(500 + seed)
    record = _random_record(rng, 40)
    weights = None if seed % 2 else rng.uniform(0.0, 1.0, LANDSCAPE_QUANTILES)
    allowed = None if seed % 4 < 2 else rng.random(40) < 0.6
    for setting in [(0.1, 0.1, 1.0), (0.2, 0.2, np.inf), (0.05, 0.03, 0.5)]:
        table = evaluate(record, [setting], weights=weights).sort("checkpoint")
        halts = table["halt"].fill_null(False).to_numpy().astype(bool)
        if allowed is not None:
            halts &= allowed
        found = np.flatnonzero(halts)
        expected = int(found[0]) if found.size else None
        assert first_halt(record, setting, weights, allowed) == expected


@pytest.mark.parametrize("seed", range(10))
def test_lowering_a_weight_never_raises_the_band(seed):
    rng = np.random.default_rng(400 + seed)
    then = _row(-30.0, rng.integers(-25, -5, size=rng.integers(1, 12)))
    now = _row(-30.0, rng.integers(-25, -2, size=rng.integers(1, 15)))
    weights = rng.uniform(0.0, 1.0, LANDSCAPE_QUANTILES)
    lower = weights.copy()
    lower[rng.integers(LANDSCAPE_QUANTILES)] *= rng.uniform(0.0, 1.0)
    for alpha in (0.0, 0.1, 0.3):
        assert band_distance(now, then, alpha, weights=lower) <= \
            band_distance(now, then, alpha, weights=weights) + 1e-12


@pytest.mark.parametrize("bad", [np.ones(3), -_UNIT, np.full(
    LANDSCAPE_QUANTILES, np.nan)])
def test_weights_must_fit_the_quantiles_and_be_finite_and_not_negative(bad):
    record = _random_record(np.random.default_rng(0), 10)
    with pytest.raises(ValueError):
        evaluate(record, _GRID, weights=bad)
