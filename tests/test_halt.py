import math
import re
import warnings

import numpy as np
import pytest
from hifuku.constants import HALT_QD_GUARD_DOUBLINGS, HALT_QD_GUARD_VARIATIONS
from hifuku.halt import (_count, budget_message, fit_models, growth_exponent,
                         qd_halts, qd_scores, variations_to_tau)


def test_qd_scores_are_sums_above_the_offset():
    sums = np.array([-30.0, -50.0]); counts = np.array([2, 3])
    assert np.allclose(qd_scores(sums, counts, -20.0), [10.0, 10.0])


def test_beta_is_the_slope_of_log_q_against_log_v():
    v = np.array([0.0, 100.0, 200.0, 400.0, 800.0])
    q = 5.0 * v ** 0.3; q[0] = 1.0
    assert growth_exponent(v, q, 4) == pytest.approx(0.3)


def test_beta_is_undecided_without_an_earlier_half_or_with_zero_q():
    v = np.array([0.0, 100.0, 200.0])
    assert growth_exponent(v, np.array([1.0, 1.0, 2.0]), 0) is None
    assert growth_exponent(v, np.array([0.0, 0.0, 2.0]), 2) is None


def _record(beta, n=12):
    v = np.array([0.0] + [100.0 * 2 ** k for k in range(n)])
    q = np.maximum(v, 1.0) ** beta
    minima = np.zeros_like(v); counts = np.ones_like(v)
    return v, q, counts, minima   # sums = q when counts = 1 and offset 0


def test_a_slow_survey_halts_after_the_guard_and_not_before():
    v, q, counts, minima = _record(0.1)
    first = next(i for i in range(len(v))
                 if qd_halts(v, q, counts, minima, i, 0.25))
    assert v[first] >= v[1] * 2 ** HALT_QD_GUARD_DOUBLINGS
    assert not qd_halts(v, q, counts, minima, 2, 0.25)


def test_a_survey_with_small_checkpoints_halts_no_sooner_than_the_floor():
    """A device fit at one walker checkpoints every few variations.  Its
    guard in doublings ends after a few dozen, and the floor holds it."""
    v = np.array([0.0] + [8.0 * k for k in range(1, 1001)])
    q = np.maximum(v, 1.0) ** 0.01
    counts = np.ones_like(v); minima = np.zeros_like(v)
    first = next(i for i in range(len(v)) if qd_halts(v, q, counts, minima, i, 0.25))
    assert v[first] >= HALT_QD_GUARD_VARIATIONS > v[1] * 2 ** HALT_QD_GUARD_DOUBLINGS


def test_a_fast_survey_never_halts():
    v, q, counts, minima = _record(0.6)
    assert not any(qd_halts(v, q, counts, minima, i, 0.25)
                   for i in range(len(v)))


@pytest.mark.parametrize("model,params", [
    ("Clench (Michaelis-Menten)", (2.0, 1e-4)),
    ("negative exponential", (100.0, 1e-4)),
    ("logarithmic", (3.0, 1e-3))])
def test_the_projection_is_where_the_fitted_beta_reaches_tau(model, params):
    from hifuku.halt import MODELS
    v_tau = variations_to_tau(model, params, 0.25)
    f = MODELS[model]
    eps = 1e-6
    beta = (math.log(f(v_tau * (1 + eps), *params)) - math.log(
        f(v_tau, *params))) / math.log(1 + eps)
    assert beta == pytest.approx(0.25, rel=1e-3)


def test_the_models_recover_their_own_curves():
    from hifuku.halt import MODELS
    v = np.geomspace(1e3, 1e6, 12)
    q = MODELS["Clench (Michaelis-Menten)"](v, 2.0, 1e-4)
    fits = fit_models(v, q)
    a, b = fits["Clench (Michaelis-Menten)"]
    assert a == pytest.approx(2.0, rel=1e-3) and b == pytest.approx(1e-4, rel=1e-3)


def test_the_budget_message_names_beta_tau_and_the_projections():
    # The logarithmic curve with a = 3, z = 1e-6 reaches tau = 0.25 past
    # the 4.2 million variations spent.
    v = np.geomspace(1e3, 4.2e6, 14)
    q = np.log1p(1e-6 * 3.0 * v) / 1e-6
    msg = budget_message(v, q, 0.35, 0.25)
    assert "0.35" in msg and "0.25" in msg and "million" in msg
    assert "(logarithmic)" in msg
    assert all(total > v[-1] for total in _totals(msg))
    assert "range, not an estimate" in msg


def test_the_budget_message_survives_undecided_beta_and_failed_fits():
    v = np.array([0.0, 100.0]); q = np.array([1.0, 1.0])
    msg = budget_message(v, q, None, 0.25)
    assert "not been measured" in msg


@pytest.mark.parametrize("model,params", [
    ("Clench (Michaelis-Menten)", (1.0, 1.0)),
    ("Clench (Michaelis-Menten)", (2.0, 1e-4)),
    ("negative exponential", (1.0, 1.0)),
    ("negative exponential", (100.0, 1e-4)),
    ("logarithmic", (1.0, 1.0)),
    ("logarithmic", (3.0, 1e-3))])
@pytest.mark.parametrize("tau", [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6,
                                 0.8])
def test_the_projection_exists_and_hits_tau_across_the_range(
        model, params, tau):
    from hifuku.halt import MODELS
    v_tau = variations_to_tau(model, params, tau)
    assert v_tau is not None and math.isfinite(v_tau)
    f = MODELS[model]
    eps = 1e-6
    beta = (math.log(f(v_tau * (1 + eps), *params)) - math.log(
        f(v_tau, *params))) / math.log(1 + eps)
    assert beta == pytest.approx(tau, rel=1e-3)


def _totals(msg):
    """The projected totals in a budget message, as numbers."""
    out = []
    for number, million in re.findall(r"about ([0-9.,e+]+)( million)?", msg):
        value = float(number.replace(",", ""))
        out.append(value * 1e6 if million else value)
    return out


def test_no_projected_total_is_at_or_below_the_variations_spent():
    # A pure power law has beta = 0.4 at every checkpoint, but each fitted
    # model saturates, so its exponent can fall to tau before the end.
    # The first checkpoint is at the floor, so the guard in doublings decides.
    v = np.array([0.0] + [HALT_QD_GUARD_VARIATIONS * 2.0 ** k for k in range(8)])
    q = 100.0 * v ** 0.4
    assert v[-1] == 128 * HALT_QD_GUARD_VARIATIONS
    msg = budget_message(v, q, 0.40, 0.25)
    assert _totals(msg) == []
    assert "No fitted model can project the cost." in msg
    assert "at or below tau already" in msg


def test_a_model_below_the_spent_variations_is_named_without_a_total():
    from hifuku.halt import MODELS
    v = np.geomspace(1e3, 1e6, 12)
    q = MODELS["Clench (Michaelis-Menten)"](v, 2.0, 1e-4)
    # The Clench fit reaches tau = 0.25 at 3 / b = 30,000 variations.
    msg = budget_message(v, q, 0.1, 0.25)
    assert "(Clench (Michaelis-Menten))" not in msg
    assert "Clench (Michaelis-Menten)" in msg
    assert "at or below tau already" in msg


def test_an_undecided_beta_names_tau_in_the_head():
    v = np.array([0.0, 100.0]); q = np.array([1.0, 1.0])
    msg = budget_message(v, q, None, 0.25)
    assert "could not halt at tau = 0.25." in msg
    assert "No fitted model can project the cost." in msg


def test_the_fit_raises_no_optimize_warning():
    from scipy.optimize import OptimizeWarning
    v = np.array([0.0] + [125.0 * 2 ** k for k in range(8)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", OptimizeWarning)
        fit_models(v, 100.0 * v ** 0.4)
        fit_models(v, np.full_like(v, 5.0))


@pytest.mark.parametrize("n,text", [
    (5, "5"), (1234, "1,200"), (999_999, "1 million"),
    (4.2e6, "4.2 million"), (9.4e7, "94 million"),
    (1.2e11, "120,000 million"), (999.6e9, "1.0e+12"),
    (2.1e15, "2.1e+15")])
def test_counts_round_first_and_then_take_a_unit(n, text):
    assert _count(n) == text


def test_projected_totals_match_the_budget_message():
    from hifuku.halt import projected_totals
    v = np.geomspace(1e3, 4.2e6, 14)
    q = np.log1p(1e-6 * 3.0 * v) / 1e-6
    totals, below = projected_totals(v, q, 0.41, 0.25)
    msg = budget_message(v, q, 0.41, 0.25)
    assert totals and sorted(_totals(msg)) == pytest.approx(
        sorted(totals.values()), rel=0.05)
    assert all(t > v[-1] for t in totals.values())


def _history(betas):
    """A doubling checkpoint series whose growth exponents are ``betas``.

    Each checkpoint doubles the variations of the one before, so the half
    checkpoint of each is the one before it, and reading k compares
    checkpoint k + 1 with checkpoint k.
    """
    v = np.array([100.0 * 2 ** k for k in range(len(betas) + 1)])
    q = [1000.0]
    for b in betas:
        q.append(q[-1] * 2.0 ** b)
    q = np.array(q)
    return v, q, np.ones_like(v), np.zeros_like(v)


def _first_halt(betas, **kw):
    v, q, counts, minima = _history(betas)
    return next((i for i in range(len(v))
                 if qd_halts(v, q, counts, minima, i, 0.25, **kw)), None)


def test_an_isolated_stall_below_tau_does_not_halt():
    """One low reading between high ones is a stall, not a slowing."""
    assert _first_halt([0.6, 0.6, 0.6, 0.6, 0.1, 0.6, 0.6, 0.6]) is None


def test_the_halt_waits_for_a_second_low_reading_one_doubling_on():
    betas = [0.6, 0.5, 0.4, 0.35, 0.2, 0.15, 0.1]
    # The first reading at or below tau (0.2) is at checkpoint 5; the reading
    # one doubling on (0.15) is at checkpoint 6, where both hold.
    assert _first_halt(betas) == 6


def test_the_single_reading_rule_halts_at_the_first_low_reading():
    """Records of schema 14 and earlier halted on one reading."""
    stall = [0.6, 0.6, 0.6, 0.6, 0.1, 0.6, 0.6, 0.6]
    assert _first_halt(stall, persist=False) == 5
    assert _first_halt([0.6, 0.5, 0.4, 0.35, 0.2, 0.15, 0.1],
                       persist=False) == 5


def test_the_projection_is_one_doubling_past_the_fitted_crossing():
    """Under persistence a halt comes one doubling after beta reaches tau."""
    from hifuku.halt import MODELS
    v = np.geomspace(1e3, 8e3, 6)
    params = (2.0, 1e-5)
    q = MODELS["Clench (Michaelis-Menten)"](v, *params)
    crossing = variations_to_tau("Clench (Michaelis-Menten)", params, 0.25)
    assert crossing == pytest.approx(3e5)
    single = _totals(budget_message(v, q, 0.9, 0.25, persist=False))
    double = _totals(budget_message(v, q, 0.9, 0.25))
    assert single and double
    assert max(double) == pytest.approx(2 * max(single), rel=0.05)
