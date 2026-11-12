import math
import numpy as np
import pytest
from hifuku.constants import HALT_QD_GUARD_DOUBLINGS
from hifuku.halt import (budget_message, fit_models, growth_exponent,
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
    v = np.geomspace(1e3, 4.2e6, 14)
    q = np.log1p(1e-3 * 3.0 * v) / 1e-3
    msg = budget_message(v, q, 0.41, 0.25)
    assert "0.41" in msg and "0.25" in msg and "million" in msg
    assert "range, not an estimate" in msg


def test_the_budget_message_survives_undecided_beta_and_failed_fits():
    v = np.array([0.0, 100.0]); q = np.array([1.0, 1.0])
    msg = budget_message(v, q, None, 0.25)
    assert "not been measured" in msg


@pytest.mark.parametrize("model,params", [
    ("Clench (Michaelis-Menten)", (1.0, 1.0)),
    ("negative exponential", (1.0, 1.0)),
    ("logarithmic", (1.0, 1.0))])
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
