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
