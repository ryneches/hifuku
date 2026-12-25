"""The shared construction of the substitution model, its Jacobi eigensystem,
the chart's closed-form inverses, and their bounds against exact values.

The model's transition matrices are compared with exp(Qt) for the model as
given, evaluated at 50 significant digits.  The forms are evaluated at the
same precision from the binary64 eigensystem, so the comparison measures the
eigensystem and the construction, which model_transition_error bounds, and
not the rounding of an engine's evaluation.
"""
from __future__ import annotations

import math
from fractions import Fraction

import mpmath
import numpy as np
import pytest

from hifuku import substitution
from hifuku.precision import UNIT_ROUNDOFF, gamma_bound, model_transition_error

TIMES = (0.0, 1e-3, 0.1, 1.0, 10.0)


def _models():
    from tests.likelihood_cases import custom_gtr
    return {"jc69": substitution.jc69(), "gtr": custom_gtr(), "lg": substitution.lg(),
            "wag": substitution.wag(), "jtt": substitution.jtt()}


MODELS = _models()


def _exact_rate_matrix(model):
    """Q of the model as given, from its binary64 exchangeabilities and
    frequencies read as exact reals, at the working precision of mpmath."""
    n = model.n_states
    f = [mpmath.mpf(float(x)) for x in model.given_freqs]
    total = mpmath.fsum(f)
    pi = [x / total for x in f]
    r = [[mpmath.mpf(0)] * n for _ in range(n)]
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            r[i][j] = r[j][i] = mpmath.mpf(float(model.exchangeabilities[k]))
            k += 1
    mu = mpmath.fsum(pi[i] * r[i][j] * pi[j] for i in range(n) for j in range(n) if j != i)
    Q = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            if i != j:
                Q[i, j] = r[i][j] * pi[j] / mu
        Q[i, i] = -mpmath.fsum(Q[i, j] for j in range(n) if j != i)
    return Q


def _computed(model, t, form):
    """The form's entries from the binary64 eigensystem, evaluated exactly to
    the working precision."""
    n = model.n_states
    U = [[mpmath.mpf(float(x)) for x in row] for row in model.U]
    lam = [mpmath.mpf(float(x)) for x in model.eigvals]
    R = [[mpmath.mpf(float(model.inv_sqrt_pi[i])) * mpmath.mpf(float(model.sqrt_pi[j]))
          for j in range(n)] for i in range(n)]
    f = (lambda x: mpmath.exp(x * t)) if form == "exp" else (lambda x: mpmath.expm1(x * t))
    out = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            m = mpmath.fsum(U[i][k] * U[j][k] * f(lam[k]) for k in range(n))
            # R~ is the product of two binary64 values, rounded, as the engines hold it.
            out[i, j] = mpmath.mpf(float(R[i][j])) * m + (1 if (form == "expm1" and i == j) else 0)
    return out


@pytest.mark.parametrize("name", list(MODELS))
def test_the_jacobi_eigensystem_converges_in_order(name):
    m = MODELS[name]
    assert np.all(np.diff(m.eigvals) >= 0.0)
    assert np.array_equal(m.S, m.S.T)
    # The largest eigenvalue of S is zero in exact arithmetic.
    assert abs(m.eigvals[-1]) < 1e-14


#: WAG and JTT differ from LG only in their exchangeabilities, and the bound is
#: derived for any reversible model, so their cases repeat the LG check.
_SAME_AS_LG = ("wag", "jtt")


@pytest.mark.parametrize("form", ["exp", "expm1"])
@pytest.mark.parametrize("name", [
    pytest.param(n, marks=pytest.mark.nested) if n in _SAME_AS_LG else n for n in MODELS])
def test_each_transition_matrix_is_within_its_bound_of_the_models_exp_qt(name, form):
    """Every entry, at every branch length, within model_transition_error of
    exp(Qt) of the model as given."""
    m = MODELS[name]
    with mpmath.workdps(50):
        Q = _exact_rate_matrix(m)
        for t in TIMES:
            exact = mpmath.expm(Q * t)
            got = _computed(m, t, form)
            bound = model_transition_error(m, t, form)
            for i in range(m.n_states):
                for j in range(m.n_states):
                    err = abs(got[i, j] - exact[i, j])
                    assert err <= bound[i, j], (name, form, t, i, j, float(err), bound[i, j])


def test_the_bound_grows_with_the_branch_length_and_is_refused_where_it_has_no_meaning():
    m = MODELS["lg"]
    assert np.all(model_transition_error(m, 10.0) >= model_transition_error(m, 0.1))
    with pytest.raises(ValueError, match="negative"):
        model_transition_error(m, -1.0)
    with pytest.raises(ValueError, match="form"):
        model_transition_error(m, 1.0, "pade")


def test_the_construction_refuses_a_model_it_cannot_build():
    with pytest.raises(ValueError, match="exchangeabilities"):
        substitution._build_model([1.0] * 5, [0.25] * 4)
    with pytest.raises(ValueError, match="positive"):
        substitution._build_model([1.0] * 6, [0.25, 0.25, 0.5, 0.0])


def test_the_jacobi_method_diagonalizes_a_matrix_with_repeated_eigenvalues():
    """JC69's S has a threefold eigenvalue; the method needs no gap."""
    lam, U = substitution.jacobi_eigh([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]])
    assert lam[0] == pytest.approx(1.0, abs=1e-15)
    assert lam[1] == pytest.approx(1.0, abs=1e-15)
    assert lam[2] == pytest.approx(4.0, abs=1e-15)
    U = np.array(U)
    assert np.allclose(U.T @ U, np.eye(3), atol=1e-15)


# ---------------------------------------------------------------------------
# The chart's closed-form inverses


def _exact_inverse(a, b, c, d):
    det = a * d - b * c
    return [d / det, -b / det, -c / det, a / det], (abs(a * d) + abs(b * c)) / abs(det)


def _inverse_error(kappa: float) -> float:
    """e_inv of docs/theory/algebra/higham2002accuracy-two-by-two-inverse.py."""
    u = UNIT_ROUNDOFF["float64"]
    g4 = gamma_bound(4, u)
    return ((1 + u) ** 2 - 1 + g4 * kappa) / (1 - g4 * kappa)


@pytest.mark.parametrize("vertices", [
    ((0.0, 0.0), (1.0, 0.0), (0.3, 0.8)),
    ((0.0, 0.0), (0.6180339887, 0.0), (0.31, 0.000123)),
    ((0.0, 0.0), (2.5, 0.0), (1.2499, 2.0e-6)),
])
def test_the_trilateration_inverses_are_within_their_bound_of_the_exact_inverses(vertices):
    from types import SimpleNamespace
    from hifuku.anchor_triangle import trilateration_arrays
    P1, P2, P3 = (np.array(p) for p in vertices)
    A_inv, M_inv, rhs_off, p3 = trilateration_arrays(SimpleNamespace(P1=P1, P2=P2, P3=P3))
    q = [[Fraction(x) for x in p] for p in vertices]
    (x1, y1), (x2, y2), (x3, y3) = q
    # The entries are rounded differences; the bound is against the exact
    # inverse of the exact matrix of the vertices.
    for got, entries in ((A_inv, (2 * (x2 - x1), 2 * (y2 - y1), 2 * (x3 - x1), 2 * (y3 - y1))),
                         (M_inv, (x1 - x3, x2 - x3, y1 - y3, y2 - y3))):
        want, kappa = _exact_inverse(*entries)
        e = _inverse_error(float(kappa))
        for g, w in zip(got, want):
            assert abs(Fraction(float(g)) - w) <= Fraction(e) * abs(w)
    assert list(p3) == [vertices[2][0], vertices[2][1]]
    assert rhs_off[0] == (P2[0] * P2[0] + P2[1] * P2[1]) - (P1[0] * P1[0] + P1[1] * P1[1])


def test_a_singular_chart_is_refused():
    from types import SimpleNamespace
    from hifuku.anchor_triangle import trilateration_arrays
    P = np.array([0.0, 0.0])
    with pytest.raises(ValueError, match="singular"):
        trilateration_arrays(SimpleNamespace(P1=P, P2=np.array([1.0, 0.0]), P3=np.array([2.0, 0.0])))
