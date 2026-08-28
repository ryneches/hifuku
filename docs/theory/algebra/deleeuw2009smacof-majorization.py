"""Verify the SMACOF majorization used by hifuku.charts.reconstruction_error.

Ref: deleeuw2009smacof, sections 2 and 3.1.

Chart selection scores a candidate set of anchor triangles by re-embedding the
pairs those triangles retain and measuring the result against every pair.  The
re-embedding is weighted multidimensional scaling, where a weight of 1 marks a
retained pair and 0 a dropped one, which is the missing-value structure the
paper describes for W.

Weighted stress has no closed form, so SMACOF minimizes it by majorization:
build a simple surrogate that sits above stress everywhere and touches it at the
current configuration, minimize the surrogate, and repeat.  Each step therefore
cannot increase stress.  The links below are checked one at a time.

    sigma(X)  = sum_{i<j} w_ij (delta_ij - d_ij(X))^2              (4)
    V         = sum_{i<j} w_ij A_ij,   A_ij = (e_i - e_j)(e_i - e_j)'  (6)
    eta^2(X)  = tr X'VX                                            (7)
    B(X)      = sum_{i<j} w_ij s_ij(X) A_ij,  s_ij = delta_ij/d_ij  (8)
    rho(X)    = tr X'B(X)X                                         (9)
    sigma(X)  = sum w delta^2 + tr X'VX - 2 tr X'B(X)X            (10)
    rho(X)   >= tr X'B(Y)Y                          (Cauchy-Schwarz)
    tau(X,Y)  = sum w delta^2 + tr X'VX - 2 tr X'B(Y)Y            (12)
    dtau/dX   = 2VX - 2B(Y)Y = 0                                   (13)
    Xbar      = V^+ B(Y) Y                       (Guttman transform, 14)
"""
import itertools

import sympy as sp

N = 3          # points
P = 2          # dimensions


def _config(name):
    return sp.Matrix(N, P, lambda i, s: sp.Symbol(f"{name}{i}{s}", real=True))


def _pairs():
    return list(itertools.combinations(range(N), 2))


def _weights():
    return {(i, j): sp.Symbol(f"w{i}{j}", nonnegative=True) for i, j in _pairs()}


def _deltas():
    return {(i, j): sp.Symbol(f"D{i}{j}", positive=True) for i, j in _pairs()}


def _A(i, j):
    """A_ij = (e_i - e_j)(e_i - e_j)': 1 on the two diagonal entries, -1 off."""
    e = sp.zeros(N, 1)
    e[i] = 1
    e[j] = -1
    return e * e.T


def _d(X, i, j):
    return sp.sqrt(sum((X[i, s] - X[j, s]) ** 2 for s in range(P)))


def check_eta_squared_is_the_quadratic_form():
    """Equation 7: tr X'VX is the weighted sum of squared distances."""
    X, w = _config("x"), _weights()
    V = sum((w[p] * _A(*p) for p in _pairs()), sp.zeros(N, N))
    lhs = sp.expand((X.T * V * X).trace())
    rhs = sp.expand(sum(w[(i, j)] * _d(X, i, j) ** 2 for i, j in _pairs()))
    assert sp.simplify(lhs - rhs) == 0
    print("  equation 7: tr X'VX = sum w_ij d_ij(X)^2")


def check_rho_is_the_weighted_sum_of_distances():
    """Equation 9: tr X'B(X)X is the weighted sum of delta_ij d_ij(X)."""
    X, w, delta = _config("x"), _weights(), _deltas()
    B = sum((w[p] * (delta[p] / _d(X, *p)) * _A(*p) for p in _pairs()),
            sp.zeros(N, N))
    lhs = sp.simplify((X.T * B * X).trace())
    rhs = sum(w[p] * delta[p] * _d(X, *p) for p in _pairs())
    assert sp.simplify(lhs - rhs) == 0
    print("  equation 9: tr X'B(X)X = sum w_ij delta_ij d_ij(X)")


def check_the_stress_decomposition():
    """Equation 10, which splits stress into a constant, a convex and a concave part."""
    X, w, delta = _config("x"), _weights(), _deltas()
    sigma = sum(w[p] * (delta[p] - _d(X, *p)) ** 2 for p in _pairs())
    const = sum(w[p] * delta[p] ** 2 for p in _pairs())
    eta2 = sum(w[p] * _d(X, *p) ** 2 for p in _pairs())
    rho = sum(w[p] * delta[p] * _d(X, *p) for p in _pairs())
    assert sp.simplify(sp.expand(sigma - (const + eta2 - 2 * rho))) == 0
    print("  equation 10: sigma = sum w delta^2 + tr X'VX - 2 tr X'B(X)X")


def check_cauchy_schwarz_bounds_the_concave_part():
    """rho(X) >= tr X'B(Y)Y, which is what makes tau sit above sigma.

    Per pair the claim is  <u, v> / |v|  <=  |u|, for u = x_i - x_j and
    v = y_i - y_j.  That is Cauchy-Schwarz, and it is an equality exactly when
    the two are parallel, which is why the surrogate touches stress at X = Y.
    """
    u = sp.Matrix(sp.symbols("u0 u1", real=True))
    v = sp.Matrix(sp.symbols("v0 v1", real=True))
    inner, nu, nv = (u.T * v)[0], sp.sqrt((u.T * u)[0]), sp.sqrt((v.T * v)[0])
    # Squared form, which sympy can settle without case analysis.
    assert sp.simplify(sp.expand(nu ** 2 * nv ** 2 - inner ** 2)) == \
        sp.simplify(sp.expand((u[0] * v[1] - u[1] * v[0]) ** 2))
    # The difference is a square, hence non-negative: |u||v| >= <u, v>.
    print("  Cauchy-Schwarz: |u||v| - <u,v> is a square, so rho(X) >= tr X'B(Y)Y")


def check_the_surrogate_touches_at_the_supporting_point():
    """tau(Y, Y) = sigma(Y): the surrogate is exact where it is built."""
    Y, w, delta = _config("y"), _weights(), _deltas()
    const = sum(w[p] * delta[p] ** 2 for p in _pairs())
    eta2 = sum(w[p] * _d(Y, *p) ** 2 for p in _pairs())
    # tr Y'B(Y)Y is the weighted sum of delta_ij d_ij(Y), by equation 9.
    cross = sum(w[p] * delta[p] * _d(Y, *p) for p in _pairs())
    tau_yy = const + eta2 - 2 * cross
    sigma_y = sum(w[p] * (delta[p] - _d(Y, *p)) ** 2 for p in _pairs())
    assert sp.simplify(sp.expand(tau_yy - sigma_y)) == 0
    print("  tau(Y, Y) = sigma(Y): the surrogate touches at the supporting point")


def check_the_guttman_stationary_point():
    """Equation 13: the surrogate is quadratic, and its gradient gives VX = B(Y)Y."""
    X, Y, w, delta = _config("x"), _config("y"), _weights(), _deltas()
    V = sum((w[p] * _A(*p) for p in _pairs()), sp.zeros(N, N))
    BY = sum((w[p] * (delta[p] / _d(Y, *p)) * _A(*p) for p in _pairs()),
             sp.zeros(N, N))
    const = sum(w[p] * delta[p] ** 2 for p in _pairs())
    tau = const + (X.T * V * X).trace() - 2 * (X.T * BY * Y).trace()
    for i in range(N):
        for s in range(P):
            grad = sp.expand(sp.diff(tau, X[i, s]))
            want = sp.expand(2 * (V * X - BY * Y)[i, s])
            assert sp.simplify(grad - want) == 0
    print("  equation 13: dtau/dX = 2VX - 2B(Y)Y, so a step solves VX = B(Y)Y")


def check_v_for_uniform_weights():
    """With every weight 1, V = n I - 11', and B(Y)Y is already centered.

    The Guttman transform then reduces to B(Y)Y / n, so the implementation may
    skip forming a pseudo-inverse in the common complete-graph case.

    A note on the source.  After equation 14 the paper remarks that with
    w_ij = 1 for all i != j, "V = 2n(I - n^-1 11')", which is twice what
    summing equation 6 over i < j gives.  The factor of two follows from
    counting each unordered pair twice, that is from summing over all ordered
    i != j.  Equation 6 sums over i < j, so this module follows equation 6 and
    the check below fixes which convention the code uses.  The Guttman
    transform is unaffected in either reading, because the same factor appears
    in V and in B.
    """
    V = sum((_A(i, j) for i, j in _pairs()), sp.zeros(N, N))
    assert sp.simplify(V - (N * sp.eye(N) - sp.ones(N, N))) == sp.zeros(N, N)
    # Every A_ij has zero row sums, so V and B(Y) do too.
    for i in range(N):
        assert sp.simplify(sum(V[i, k] for k in range(N))) == 0
    Y, delta = _config("y"), _deltas()
    BY = sum(((delta[p] / _d(Y, *p)) * _A(*p) for p in _pairs()), sp.zeros(N, N))
    for i in range(N):
        assert sp.simplify(sum(BY[i, k] for k in range(N))) == 0
    print("  uniform weights: V = n I - 11', and B(Y) has zero row sums")


def check_dropping_edges_lowers_raw_stress():
    """Why the score cannot be raw stress.

    Stress sums only over pairs with positive weight, so setting a weight to
    zero deletes a non-negative term.  A thinner candidate set therefore scores
    lower whatever it does to the configuration, which is an artifact of the
    edge count.  reconstruction_error scores over every pair for this reason.
    """
    X, w, delta = _config("x"), _weights(), _deltas()
    full = sum(w[p] * (delta[p] - _d(X, *p)) ** 2 for p in _pairs())
    dropped = _pairs()[0]
    thinned = full - w[dropped] * (delta[dropped] - _d(X, *dropped)) ** 2
    difference = sp.simplify(full - thinned)
    # The deleted term is a weight times a square: never negative.
    assert difference == w[dropped] * (delta[dropped] - _d(X, *dropped)) ** 2
    print("  dropping a pair removes a non-negative term from raw stress,")
    print("  so a thinner set scores lower for free; the score must span all pairs")


if __name__ == "__main__":
    print("de Leeuw and Mair 2009: SMACOF by majorization")
    check_eta_squared_is_the_quadratic_form()
    check_rho_is_the_weighted_sum_of_distances()
    check_the_stress_decomposition()
    check_cauchy_schwarz_bounds_the_concave_part()
    check_the_surrogate_touches_at_the_supporting_point()
    check_the_guttman_stationary_point()
    check_v_for_uniform_weights()
    check_dropping_edges_lowers_raw_stress()
    print("\nSMACOF majorization verified.")
