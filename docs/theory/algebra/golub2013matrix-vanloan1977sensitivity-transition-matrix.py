"""Derive a bound on each transition matrix that the engines compute, against
the transition matrix exp(Qt) of the model as given.

The model
---------
A reversible substitution model is given by exchangeabilities r_ij = r_ji > 0
and stationary frequencies pi_i > 0 that sum to one, as exact real numbers.
Its rate matrix is Q_ij = r_ij pi_j / mu for i != j, Q_ii = -sum_{j != i} Q_ij,
with mu = sum_i pi_i sum_{j != i} r_ij pi_j, so that the mean rate is one
(tavare1986gtr, Eq. 2.11 for the detailed balance pi_i Q_ij = pi_j Q_ji).
The transition matrix is P(t) = exp(Qt), t >= 0 (tavare1986gtr, Eq. 2.7).

The computation
---------------
With D = diag(pi), the matrix S = D^(1/2) Q D^(-1/2) is symmetric.  The
engines hold a floating-point S~ = S + dS, an eigenvalue matrix
Lambda~ = diag(lambda~_l) and an eigenvector matrix U~ computed from S~, and
the factors R~_ij of R_ij = sqrt(pi_j / pi_i).  Without the rounding of the
final evaluation, which transition_matrix_error bounds, an engine computes

    exp form:    P~_ij = R~_ij (U~ exp(Lambda~ t) U~^T)_ij,
    expm1 form:  P~_ij = delta_ij + R~_ij (U~ expm1(Lambda~ t) U~^T)_ij.

Result
------
Let tau, phi, sigma, s and l be numbers with

    ||U~^T U~ - I||_2 <= tau < 1,   ||S~ U~ - U~ Lambda~||_2 <= phi,
    ||dS||_2 <= sigma,   ||S~||_2 <= s,   max_l |lambda~_l| <= l,

lambda_+ = max(0, max_l lambda~_l), and |R~_ij - R_ij| <= rho R_ij.  Put

    eta  = phi + sigma + tau (s + l),
    B(t) = tau (1 + sqrt(1 + tau)) exp(lambda_+ t) + t eta exp(eta t).

Then for every t >= 0 and every i, j:

    ||U~ exp(Lambda~ t) U~^T - exp(S t)||_2 <= B(t),
    |P~_ij - P_ij(t)| <= R_ij ((1 + rho) B(t) + rho)            (exp form),
    |P~_ij - P_ij(t)| <= R_ij ((1 + rho)(B(t) + tau) + rho) + delta_ij rho
                                                                 (expm1 form).

B is increasing in each of tau, phi, sigma, s and l, so any upper bound on
each, such as a Frobenius norm in place of a 2-norm, gives a valid bound.
tau, phi, sigma, s, l, lambda_+ and rho are free symbols here.  The code
evaluates tau, phi and s from the computed U~, Lambda~ and S~ in exact
rational arithmetic, and sigma and rho from the rounding analysis of the
construction of S~ and R~
(higham2002accuracy-tavare1986gtr-model-construction.py).

The three steps follow golub2013matrix (8.1.5)-(8.1.7) for the orthogonal
polar factor W of U~, and vanloan1977sensitivity (3.5) for the exponential
of the normal matrix S, whose largest eigenvalue is zero.

Ref: tavare1986gtr (Eqs. 2.7, 2.11); golub2013matrix (Section 8.1.4,
Theorem 8.1.16 and eqs. (8.1.5)-(8.1.7)); vanloan1977sensitivity (eqs. (1.3),
(2.12) and (3.5)); higham2008functions (Section 4.5; Theorem 10.16).
Implemented in hifuku.precision.model_transition_error.
"""
import sympy as sp

# ---------------------------------------------------------------------------
# 1. The symmetric matrix S, for a general three-state model.  The algebra
#    of every step below is the same for any number of states.

pi1, pi2, pi3 = sp.symbols("pi1 pi2 pi3", positive=True)
r12, r13, r23 = sp.symbols("r12 r13 r23", positive=True)
pis = [pi1, pi2, pi3]
r = {(0, 1): r12, (0, 2): r13, (1, 2): r23}
r.update({(j, i): v for (i, j), v in list(r.items())})
n = 3
mu = sum(pis[i] * sum(r[i, j] * pis[j] for j in range(n) if j != i) for i in range(n))
Q = sp.zeros(n, n)
for i in range(n):
    for j in range(n):
        if i != j:
            Q[i, j] = r[i, j] * pis[j] / mu
    Q[i, i] = -sum(Q[i, j] for j in range(n) if j != i)
Dh = sp.diag(*[sp.sqrt(p) for p in pis])
Dhi = sp.diag(*[1 / sp.sqrt(p) for p in pis])
S = (Dh * Q * Dhi).applyfunc(sp.simplify)

# Detailed balance, the symmetry of S, and its explicit entries
# S_ij = r_ij sqrt(pi_i pi_j) / mu.
for i in range(n):
    for j in range(n):
        assert sp.simplify(pis[i] * Q[i, j] - pis[j] * Q[j, i]) == 0
        assert sp.simplify(S[i, j] - S[j, i]) == 0
        if i != j:
            assert sp.simplify(S[i, j] - r[i, j] * sp.sqrt(pis[i] * pis[j]) / mu) == 0
# The mean rate is one.
assert sp.simplify(-sum(pis[i] * Q[i, i] for i in range(n)) - 1) == 0
# Q = D^(-1/2) S D^(1/2), so Q^k = D^(-1/2) S^k D^(1/2) for every k and
# exp(Qt) = D^(-1/2) exp(St) D^(1/2): P_ij = sqrt(pi_j / pi_i) exp(St)_ij.
assert (Dhi * S * Dh - Q).applyfunc(sp.simplify) == sp.zeros(n, n)
for k in (2, 3):
    assert (Dhi * S**k * Dh - Q**k).applyfunc(sp.simplify) == sp.zeros(n, n)
print("1. S is symmetric, S_ij = r_ij sqrt(pi_i pi_j)/mu, and P_ij = sqrt(pi_j/pi_i) exp(St)_ij")

# ---------------------------------------------------------------------------
# 2. The largest eigenvalue of S is zero.  S sqrt(pi) = 0, and
#    x^T S x = -(1/mu) sum_{i<j} r_ij (sqrt(pi_j) x_i - sqrt(pi_i) x_j)^2 <= 0,
#    so S is negative semidefinite and alpha(S) = 0.  S is normal, so
#    ||exp(St)||_2 = exp(alpha(S) t) = 1 (vanloan1977sensitivity (2.12)), and
#    every entry of exp(St) has modulus at most 1.

assert (S * sp.Matrix([sp.sqrt(p) for p in pis])).applyfunc(sp.simplify) == sp.zeros(n, 1)
x = sp.symbols("x0:3", real=True)
xv = sp.Matrix(x)
quad = (xv.T * S * xv)[0]
sos = -sum(r[i, j] * (sp.sqrt(pis[j]) * x[i] - sp.sqrt(pis[i]) * x[j])**2
           for i in range(n) for j in range(i + 1, n)) / mu
assert sp.simplify(quad - sos) == 0
print("2. S sqrt(pi) = 0 and x^T S x is minus a sum of squares, so alpha(S) = 0")

# ---------------------------------------------------------------------------
# 3. The orthogonal polar factor.  Let U~ = W H with W orthogonal, and
#    sigma_i the singular values of U~.  ||U~^T U~ - I||_2 = max |sigma_i^2 - 1|
#    and ||W - U~||_2 = max |1 - sigma_i| (golub2013matrix (8.1.7)).  For
#    sigma >= 0, |1 - sigma| <= |1 - sigma^2|, because
#    1 - sigma^2 = (1 - sigma)(1 + sigma) and 1 + sigma >= 1.  So
#    ||W - U~||_2 <= tau whichever singular value is extreme, and
#    ||U~||_2^2 = max sigma_i^2 <= 1 + tau (golub2013matrix (8.1.6)).

sig = sp.symbols("sigma", nonnegative=True)
# |1 - sigma^2| = |1 - sigma| (1 + sigma) >= |1 - sigma|, since 1 + sigma >= 1.
assert sp.expand((1 - sig) * (1 + sig) - (1 - sig**2)) == 0
assert sp.ask(sp.Q.nonnegative(1 + sig - 1)) is True
print("3. |1 - sigma| <= |1 - sigma^2| for sigma >= 0, so ||W - U~||_2 <= tau")

# ---------------------------------------------------------------------------
# 4-5.  Two identities of matrices of any size, with X = exp(Lambda~ t).
#
#    U~ X U~^T - W X W^T = (U~ - W) X U~^T + W X (U~ - W)^T, so
#    ||U~ X U~^T - W X W^T||_2 <= tau ||X||_2 (||U~||_2 + 1)
#                              <= tau (1 + sqrt(1 + tau)) exp(lambda_+ t).
#
#    W X W^T = exp(W Lambda~ W^T t) exactly, since W is orthogonal.  With
#    E = W Lambda~ W^T - S and W^T W = I, E W = -(S W - W Lambda~), so
#    ||E||_2 = ||S W - W Lambda~||_2, and with F = S~ U~ - U~ Lambda~,
#    S W - W Lambda~ = F + S~ (W - U~) - (W - U~) Lambda~ - dS W, so
#    ||E||_2 <= phi + tau (s + l) + sigma = eta.

m = sp.Symbol("m", integer=True, positive=True)
U, W, X, Sm, dS, L = (sp.MatrixSymbol(name, m, m) for name in ("U", "W", "X", "S", "dS", "L"))


def is_zero(expr) -> bool:
    """True when a matrix expression expands to the zero matrix."""
    out = sp.expand(expr)
    return out == 0 or isinstance(out, sp.ZeroMatrix)


assert is_zero(U * X * U.T - W * X * W.T - ((U - W) * X * U.T + W * X * (U - W).T))
St = Sm + dS
F = St * U - U * L
assert is_zero((Sm * W - W * L) - (F + St * (W - U) - (W - U) * L - dS * W))
# E W = (W L W^T - S) W = W L (W^T W) - S W, which is W L - S W when W^T W = I.
E = W * L * W.T - Sm
assert is_zero(E * W - (W * L * (W.T * W) - Sm * W))
print("4. U~ X U~^T - W X W^T = (U~ - W) X U~^T + W X (U~ - W)^T")
print("5. ||E||_2 = ||S W - W Lambda~||_2 <= phi + tau (s + l) + sigma")

# ---------------------------------------------------------------------------
# 6. The exponential.  S is normal and alpha(S) = 0, so
#    vanloan1977sensitivity (3.5) gives, for any perturbation E,
#    ||exp((S + E) t) - exp(S t)||_2 <= t ||E||_2 exp(||E||_2 t) ||exp(S t)||_2
#                                     = t ||E||_2 exp(||E||_2 t),
#    and t y exp(y t) is increasing in y >= 0, so ||E||_2 <= eta gives
#    t eta exp(eta t).  With step 4, the triangle inequality gives B(t).

t, y = sp.symbols("t y", nonnegative=True)
assert sp.simplify(sp.diff(t * y * sp.exp(y * t), y) - t * sp.exp(y * t) * (1 + y * t)) == 0
tau, phi, sgm, s_, l_, lam_p, rho = sp.symbols("tau phi sigma s l lambda_p rho", nonnegative=True)
eta = phi + sgm + tau * (s_ + l_)
B = tau * (1 + sp.sqrt(1 + tau)) * sp.exp(lam_p * t) + t * eta * sp.exp(eta * t)
for v in (tau, phi, sgm, s_, l_):
    d = sp.diff(B, v)
    # Every term of each derivative is a product of nonnegative factors.
    assert all(sp.ask(sp.Q.nonnegative(term)) is True for term in sp.Add.make_args(sp.expand(d)))
print("6. B(t) =", B)
print("   B is increasing in tau, phi, sigma, s and l")

# ---------------------------------------------------------------------------
# 7. The expm1 form.  I + U~ (X - I) U~^T = U~ X U~^T + (I - U~ U~^T), and for
#    a square U~ the matrices U~ U~^T and U~^T U~ have the same eigenvalues
#    (they are similar: U~^T (U~ U~^T) = (U~^T U~) U~^T, and U~ is nonsingular
#    when tau < 1), so ||I - U~ U~^T||_2 = ||U~^T U~ - I||_2 <= tau.

assert is_zero(sp.Identity(m) + U * (X - sp.Identity(m)) * U.T
               - (U * X * U.T + (sp.Identity(m) - U * U.T)))
a = sp.Matrix(2, 2, sp.symbols("u0:4", real=True))
lam = sp.Symbol("lam")
assert sp.expand((a * a.T).charpoly(lam).as_expr() - (a.T * a).charpoly(lam).as_expr()) == 0
print("7. the expm1 form adds I - U~ U~^T, with ||I - U~ U~^T||_2 <= tau")

# ---------------------------------------------------------------------------
# 8. One entry.  P_ij = R_ij exp(St)_ij (step 1), |exp(St)_ij| <= 1 (step 2),
#    and every entry of a matrix has modulus at most its 2-norm.  With
#    M~ = U~ exp(Lambda~ t) U~^T, |M~_ij - exp(St)_ij| <= B and |M~_ij| <= 1 + B,
#    so for |R~_ij - R_ij| <= rho R_ij,
#    |R~_ij M~_ij - R_ij exp(St)_ij|
#        <= |R~_ij - R_ij| |M~_ij| + R_ij |M~_ij - exp(St)_ij|
#        <= R_ij (rho (1 + B) + B) = R_ij ((1 + rho) B + rho).
#
#    The expm1 form computes delta_ij + R~_ij (N_ij - delta_ij), with
#    N = M~ + (I - U~ U~^T), so |N_ij - exp(St)_ij| <= B + tau.  It differs
#    from R~_ij N_ij by delta_ij (1 - R~_ii), and R_ii = 1 makes
#    |1 - R~_ii| <= rho, so the bound is
#    R_ij ((1 + rho)(B + tau) + rho) + delta_ij rho.

Rij, Rt, Nij, Ex, dlt = sp.symbols("R_ij Rt N_ij Ex delta_ij", real=True)
# The exp form: R~ M~ - R e = (R~ - R) M~ + R (M~ - e).
Mt = sp.Symbol("Mt", real=True)
assert sp.expand(Rt * Mt - Rij * Ex - ((Rt - Rij) * Mt + Rij * (Mt - Ex))) == 0
# The expm1 form: delta + R~ (N - delta) - R e = R~ N - R e + delta (1 - R~).
expm1_form = dlt + Rt * (Nij - dlt)
assert sp.expand(expm1_form - Rij * Ex - ((Rt * Nij - Rij * Ex) + dlt * (1 - Rt))) == 0
print("8. |P~_ij - P_ij| <= R_ij ((1 + rho) B + rho) for the exp form, and")
print("   R_ij ((1 + rho)(B + tau) + rho) + delta_ij rho for the expm1 form")
