"""Derive the rounding error of the symmetric matrix S~ and the factors R~
that the shared model construction computes, against the model as given.

The model as given
------------------
Frequencies f_i > 0 (i = 1..n) and exchangeabilities r_ij = r_ji > 0
(i != j), as the floating-point numbers the model holds, read as exact
reals.  pi_i = f_i / sum_k f_k, mu = sum_i pi_i sum_{j != i} r_ij pi_j, and

    S_ij = r_ij sqrt(pi_i pi_j) / mu   (i != j),
    S_ii = -(sum_{j != i} r_ij pi_j) / mu,
    R_ij = sqrt(pi_j / pi_i),

the symmetric matrix and the scaling of the reversible rate matrix
(golub2013matrix-vanloan1977sensitivity-transition-matrix.py, item 1).

The construction
----------------
In binary64 with rounding to nearest, in this order, each step one rounded
operation unless stated:

1. sum = ((f_1 + f_2) + f_3) + ... + f_n, left to right;
2. pi~_i = f_i / sum;
3. q_i = sqrt(pi~_i), and w_i = 1 / q_i;
4. b_ij = r_ij * pi~_j for j != i, and d_i = sum over j != i, in increasing
   j, of b_ij, left to right;
5. mu~ = sum over i, in increasing i, of pi~_i * d_i, left to right;
6. S~_ij = ((r_ij * q_i) * q_j) / mu~ for i < j, and S~_ji = S~_ij;
7. S~_ii = -(d_i / mu~);
8. R~_ij = w_i * q_j.

Every sum adds positive terms, so no step cancels.

Result
------
With u the unit roundoff and gamma_k = k u / (1 - k u):

    |S~_ij - S_ij| <= gamma_K |S_ij|  for every i, j,   K = 6 n + 4,
    ||dS||_2 <= sigma = gamma_K / (1 - gamma_K) ||S~||_F,
    |R~_ij - R_ij| <= rho R_ij,   rho = gamma_6.

u is a free symbol; the code takes the binary64 value from
hifuku.constants.

Ref: higham2002accuracy (eq. (2.4), the standard model, which (2.4) also
assumes for the square root; Lemma 3.1 and Lemma 3.3, the theta and gamma
algebra; eq. (3.5) for a sum of positive terms); tavare1986gtr (Eq. 2.11,
q_ij = r_ij pi_j); ecma2026 (Sections 6.1.6.1 and 21.3.2.33).
Implemented in hifuku.substitution (the shared construction),
hifuku.precision.model_transition_error, and docs/app/model.js.
"""
import sympy as sp

u, x = sp.symbols("u x", positive=True)
n = sp.Symbol("n", integer=True, positive=True)


def gamma(k):
    return k * u / (1 - k * u)


# ---------------------------------------------------------------------------
# 1. Square roots of perturbed values.  Under (2.4) a computed square root is
#    sqrt(a)(1 + delta), |delta| <= u.  The argument may carry 1 + theta_k
#    itself; the root carries (1 + theta_k)^(1/2), and
#    |(1 + x)^(1/2) - 1| = |x| / ((1 + x)^(1/2) + 1) <= |x|,
#    so (1 + theta_k)^(1/2) is again of the form 1 + theta_k.  For a single
#    rounding, |(1 + delta)^(-1/2) - 1| <= u / (1 - u) = gamma_1, because
#    (1 - u)^(-1/2) - 1 <= (1 - u)^(-1) - 1 for 0 < u < 1.

assert sp.simplify(sp.sqrt(1 + x) - 1 - x / (sp.sqrt(1 + x) + 1)) == 0
# (1 - u)^(-1/2) <= (1 - u)^(-1): 1 - u < 1, and a square root of a number
# greater than one is smaller than the number.
lhs, rhs = 1 / sp.sqrt(1 - u), 1 / (1 - u)
assert sp.simplify(rhs**2 / lhs**2 - rhs) == 0
# (1 + delta)^(-1/2) - 1 for delta in [-u, u] is largest at delta = -u.
assert sp.simplify(rhs - 1 - gamma(1)) == 0
print("1. (1 + theta_k)^(1/2) = 1 + theta_k, and |(1 + delta)^(-1/2) - 1| <= gamma_1")

# ---------------------------------------------------------------------------
# 2. The counts.  Each line gives the k of the 1 + theta_k that the computed
#    value carries, by Lemma 3.1 and Lemma 3.3 ((1 + theta_j)(1 + theta_k) =
#    1 + theta_(j+k), and a quotient counts as a product, rho_i = -1).  A sum
#    of m positive terms, each carrying 1 + theta_k, carries 1 + theta_(k+m-1)
#    as a whole (eq. (3.5) with positive terms, so the relative error of the
#    sum is at most that of its worst term).

k_sum = n - 1                    # step 1: n - 1 additions
k_pi = k_sum + 1                 # step 2: one division
k_q = k_pi + 1                   # step 3: the root keeps k_pi (item 1), plus its rounding
k_b = k_pi + 1                   # step 4: one product with an exact r_ij
k_d = k_b + (n - 1) - 1          # step 4: n - 1 terms, n - 2 additions
k_mu_term = k_pi + k_d + 1       # step 5: pi~_i * d_i
k_mu = k_mu_term + n - 1         # step 5: n terms, n - 1 additions
k_off = 2 * k_q + 2 + k_mu + 1   # step 6: two products, then the division
k_diag = k_d + k_mu + 1          # step 7: one division; the negation is exact

assert sp.expand(k_mu - (4 * n - 1)) == 0
assert sp.expand(k_off - (6 * n + 4)) == 0
assert sp.expand(k_diag - (6 * n - 1)) == 0
K = sp.Max(k_off, k_diag)
assert sp.simplify(K - (6 * n + 4)) == 0
print("2. S~_ij carries 1 + theta_k with k =", sp.expand(k_off), "off the diagonal and",
      sp.expand(k_diag), "on it; K =", sp.simplify(K))

# ---------------------------------------------------------------------------
# 3. From the entries to the norm.  |dS_ij| <= gamma_K |S_ij| and
#    |S_ij| <= |S~_ij| / (1 - gamma_K), so
#    ||dS||_2 <= ||dS||_F <= gamma_K / (1 - gamma_K) ||S~||_F.

gK = gamma(6 * n + 4)
sigma_factor = gK / (1 - gK)
print("3. sigma / ||S~||_F =", sp.simplify(sigma_factor))

# ---------------------------------------------------------------------------
# 4. The factors R~.  pi~_j / pi~_i = (f_j / f_i)(1 + delta_j)/(1 + delta_i):
#    the computed sum is common to both and cancels exactly.  So
#    R~_ij = w_i q_j = sqrt(f_j / f_i) (1 + delta_j)^(1/2) (1 + delta_i)^(-1/2)
#            (1 + delta_qj)(1 + delta_qi)^(-1)(1 + delta_w)(1 + delta_R),
#    six factors, each within gamma_1 of one (item 1), and R_ij =
#    sqrt(pi_j / pi_i) = sqrt(f_j / f_i).  So rho = gamma_6.  On the diagonal,
#    R~_ii = fl(fl(1 / q_i) q_i) carries two roundings, within gamma_2 <= gamma_6.

f_i, f_j, s_tilde, d_i, d_j = sp.symbols("f_i f_j s_tilde delta_i delta_j", positive=True)
ratio = ((f_j / s_tilde) * (1 + d_j)) / ((f_i / s_tilde) * (1 + d_i))
assert sp.simplify(ratio - (f_j / f_i) * (1 + d_j) / (1 + d_i)) == 0
print("4. rho = gamma_6")
