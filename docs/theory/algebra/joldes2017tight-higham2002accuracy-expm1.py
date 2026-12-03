"""Derive the error bound of the float-float expm1 of the WGSL engine, and of
one entry of a transition matrix rebuilt with it.

The algorithm
-------------
For a float-float x <= 1/2:

- if x <= L, return -1;
- otherwise k = round(x / ln 2), an integer held in float32;
  r = x - k ln2, by one ff_mul_f of the float-float constant ln2 and one
  ff_add;
- e = r P(r), with P(r) = 1 + r/2 (1 + r/3 (... (1 + r/N))) by Horner's rule
  in float-float, each 1/n a float-float constant;
- the result is 2^k e + (2^k - 1): 2^k e scales both parts, and 2^k - 1 is the
  exact pair ff_two_sum(2^k, -1).

The transition matrix uses the expm1 form
P = I + D^(-1/2) U diag(expm1(lambda t)) U^T D^(1/2), whose terms for an
off-diagonal entry scale with t, as the entry does.

Result
------
With u the float32 unit roundoff, eps_m and eps_a the relative bounds of
ff_mul and ff_add, and delta_c the error of a float64 value split into two
float32 parts:

- expm1: relative error at most rho_x (printed at the end, as a formula in
  the free symbols), and an absolute term from devices that flush subnormal
  values, at most A_x = 2 (3N + 6) 2^-126;
- one entry: within the bound of transition_matrix_error, which item 8 gives;
- the exp form and the expm1 form of a float64 eigensystem differ by
  Omega_ij = R_ij (U U^T)_ij - delta_ij at every t (item 10), because the
  float64 U is orthonormal only to rounding.  A comparison of this engine
  with the CUDA engine, or with the model's p_t, adds |Omega_ij| and the
  rounding of its float64 value (item 11).

The constants N and L are chosen here from mathematical constants alone;
eps_m, eps_a and delta_c are free symbols, and the numerical value of the
bound follows from the values hifuku.constants gives them.

Ref: joldes2017tight (the float-float operations and their bounds);
muller2022formalization (Theorems 2.7 and 2.8, the product bound);
higham2002accuracy (Lemma 3.1; eq. (3.5), recursive summation).
Implemented in hifuku.constants.FF_EXPM1_TERMS and FF_EXPM1_FLOOR,
hifuku.precision.ff_expm1_error, transition_matrix_error and form_difference, and
hifuku/wgsl/ff_expm1.wgsl.
"""
import sympy as sp

eps_m, eps_a, delta_c, v = sp.symbols("eps_m eps_a delta_c v", positive=True)
ln2 = sp.log(2)

# 1. delta_c.  A float64 value y split as hi = fl32(y), lo = fl32(y - hi):
#    y - hi is exact in float64, |y - hi| <= 2^-24 |y|, and rounding it to
#    float32 errs by at most 2^-24 |y - hi| <= 2^-48 |y|.  The float64 value
#    of a constant such as ln 2 or 1/n is itself within 2^-53 of the real.
delta_c_value = sp.Rational(1, 2**48) + sp.Rational(1, 2**53)
print("1. delta_c =", delta_c_value, "=", sp.N(delta_c_value, 4))

# 2. The saturation point.  For x <= L, |expm1(x) - (-1)| = e^x <= e^L, and
#    the result, -1, is then exact to 2^-50.  L = -35 is the largest integer
#    with e^L <= 2^-50.
L = -35
assert sp.exp(L) <= sp.Rational(1, 2**50) < sp.exp(L + 1)
print("2. L =", L, " e^L =", sp.N(sp.exp(L), 4))

# 3. The reduction.  k is round(q) with q = fl(fl(x_hi) * fl(1 / ln 2)) in
#    float32: three roundings, so q = (x / ln 2)(1 + theta), |theta| <= gamma_3(u),
#    and |x / ln 2 - k| <= 1/2 + (|L| / ln 2) gamma_3(u).  Hence
#    |x - k ln 2| <= r_max = ln 2 / 2 + |L| gamma_3(u), and -kmax <= k <= 1,
#    with kmax = 50 (|L| / ln 2 = 50.49, and the rounding cannot reach 50.5)
#    and k <= 1 because x <= 1/2 gives x / ln 2 (1 + gamma_3(u)) < 3/2.
#    The computed r differs from x - k ln 2 by at most
#    delta_r(k) = |k| ln 2 (delta_c + eps_m + delta_c eps_m) (1 + eps_a) + eps_a r_max.
#    For k = 0, r = x exactly.
u = sp.Rational(1, 2**24)
gamma3 = 3 * u / (1 - 3 * u)
kmax = int(sp.floor(sp.Abs(L) / ln2 + sp.Rational(1, 2)))
assert kmax == 50
assert sp.Abs(L) / ln2 * (1 + gamma3) < kmax + sp.Rational(1, 2)
assert sp.Rational(1, 2) / ln2 * (1 + gamma3) < sp.Rational(3, 2)
r_max = ln2 / 2 + sp.Abs(L) * gamma3
kk = sp.Symbol("k", integer=True)
delta_r = (sp.Abs(kk) * ln2 * (delta_c + eps_m + delta_c * eps_m) * (1 + eps_a)
           + eps_a * r_max)
print("3. -", kmax, "<= k <= 1, r_max = ln 2 / 2 +", sp.N(sp.Abs(L) * gamma3, 3),
      " delta_r(k) =", delta_r)

# 4. The Taylor degree.  With the Lagrange remainder,
#    |expm1(r) - r P_N(r)| <= |r|^(N+1) e^|r| / (N+1)!, and |expm1(r)| >= |r| e^-|r|,
#    so the relative truncation error is at most |r|^N e^(2|r|) / (N+1)!,
#    increasing in |r|.  N is the smallest degree with this below 2^-48 at
#    |r| = R = r_max + 10^-11.  This R holds when delta_r(kmax) <= 10^-11, a
#    condition on eps_m, eps_a and delta_c that
#    hifuku.precision.ff_expm1_error checks for their float32 values.
# Evaluated to 60 significant digits, far beyond what any comparison below
# needs, so that each inequality is checked as a number.
R_num = sp.N(r_max + sp.Rational(1, 10**11), 60)
N = 1
while not (R_num**N * sp.exp(2 * R_num) / sp.factorial(N + 1) <= sp.Rational(1, 2**48)):
    N += 1
assert N == 12
tau = sp.Rational(1, 2**48)
print("4. N =", N)

# 5. The Horner chain.  p_N = 1, p_n = 1 + (r c_n) p_(n+1) for n = N-1 .. 1,
#    with c_n = 1/(n+1) as a float-float constant.  The term t_n = r c_n p_(n+1)
#    has |t_n| <= R e^R / 2 <= 1/4, so |1 + t_n| >= 3/4, and an error rho in
#    p_(n+1) reaches p_n multiplied by |t_n| / |1 + t_n| <= 1/3.  Each level adds
#    delta_c + 2 eps_m to the term and eps_a to the sum, so
#    rho_n <= (rho_(n+1) + delta_c + 2 eps_m) / 3 + eps_a, whose limit, and
#    bound for every n, is rho_p = (delta_c + 2 eps_m) / 2 + 3 eps_a / 2.
t_max = R_num * sp.exp(R_num) / 2
assert t_max <= sp.Rational(1, 4)
rho = sp.symbols("rho")
fixed = sp.solve(sp.Eq(rho, (rho + delta_c + 2 * eps_m) / 3 + eps_a), rho)[0]
rho_p = (delta_c + 2 * eps_m) / 2 + 3 * eps_a / 2
assert sp.simplify(fixed - rho_p) == 0
print("5. |t| <= 1/4; Horner relative error rho_p =", rho_p)

# 6. expm1(r) = r P(r): one more product, and the truncation.
rho_e = rho_p + eps_m + tau
print("6. relative error of e = expm1(r):", rho_e)

# 7. The reconstruction, result = 2^k e + (2^k - 1), with 2^k e and 2^k - 1
#    exact.  The errors of e (relative) and of r (absolute, times e^r through
#    the derivative of expm1) reach the result scaled by 2^k, and the final
#    ff_add adds eps_a relative to the result.
#    k = 0: the result is e, with relative rho_e.
#    k <= -1: |result| = 1 - 2^k e^r >= 1 - e^R / 2 =: m, 2^k |e| <= (e^R - 1) / 2,
#    and 2^k delta_r(k) <= delta_r(1) / 2, because 2^k |k| <= 1/2 and
#    2^k <= 1/2 for every k <= -1.  The reduction error grows with |k| but
#    the scale 2^k shrinks it faster, so the worst k is -1 or -2.
#    k = 1: |r| <= R from item 3 and x <= 1/2, so r = x - ln 2 lies in
#    [-R, 1/2 - ln 2], below zero.  Then
#    result = 2 e^r - 1 >= 2 e^(-R) - 1 =: m1, |e| <= 1 - e^(-R), and the
#    derivative e^r is at most 1.
for k_value in range(-kmax, 0):
    assert 2**sp.Integer(k_value) * abs(k_value) <= sp.Rational(1, 2)
assert sp.Rational(1, 2) - ln2 < 0
m = 1 - sp.exp(R_num) / 2
e_max = (sp.exp(R_num) - 1) / 2
assert m >= sp.Rational(29, 100)
delta_r1 = delta_r.subs(kk, 1)
rho_neg = (e_max * rho_e + sp.exp(R_num) / 2 * delta_r1) / m + eps_a
m1 = 2 * sp.exp(-R_num) - 1
assert m1 >= sp.Rational(41, 100)
rho_pos = (2 * (1 - sp.exp(-R_num)) * rho_e + 2 * delta_r1) / m1 + eps_a
saturation = sp.exp(L) / (1 - sp.exp(L))
rho_x = sp.Max(rho_e, rho_neg, rho_pos, saturation)
print("7. relative error of the result: k = 0:", rho_e)
print("   k <= -1:", rho_neg)
print("   k = 1:", rho_pos)
print("   x <= L:", sp.N(saturation, 4))

# 8. One entry.  P_ij = delta_ij + R_ij sum_l U_il U_jl E_l, with float-float
#    U, R and lambda (each within delta_c of its float64 value) and
#    E_l = expm1(x_l), x_l = lambda_l t by one ff_mul_f.  The error of x_l is
#    at most (delta_c + eps_m) |x_l|, and |x| e^x <= |expm1(x)| for x <= 0, so
#    it adds delta_c + eps_m to the relative error of E_l.  Each term carries
#    two products and two split inputs; the sum of S terms carries at most
#    (S - 1) eps_a of the sum of the absolute values of its terms (recursive
#    summation, as Higham's (3.5) with eps_a for u, to first order); R adds
#    delta_c + eps_m; the diagonal's 1 adds eps_a relative to the entry.  With
#    T = R_ij sum_l |U_il U_jl E_l| and C = R_ij sum_l |U_il U_jl|:
#      error <= T (rho_x + delta_c + eps_m + 2 delta_c + 2 eps_m + (S - 1) eps_a
#                  + delta_c + eps_m) + C A_x + eps_a (1 + T) + (3S + 3) 2^-126.
S, T, C, A_x = sp.symbols("S T C A_x", positive=True)
entry_ff = (T * (rho_x + 4 * delta_c + 4 * eps_m + (S - 1) * eps_a)
            + C * A_x + eps_a * (1 + T) + (3 * S + 3) / sp.Integer(2)**126)
print("8. float-float entry error <=", entry_ff)

# 9. The CUDA engine's exp form in float64.  Each term U_il e^(lambda t) U_jl
#    carries the exp (two roundings, for a library within one unit in the last
#    place) and two products; the sum adds S - 1; the two final products by
#    inv_sqrt_pi and sqrt_pi add two.  So each term carries at most S + 5
#    factors (1 + delta), and by (3.5) the error is gamma_(S+5)(v) T_exp, with
#    T_exp = inv_sqrt_pi_i sqrt_pi_j sum_l |U_il U_jl e^(lambda_l t)|.
#    The argument x = lambda_l t is itself rounded, to x (1 + delta) with
#    |delta| <= v, which changes e^x by a factor e^(x delta), within
#    |x| v e^(|x| v) <= |x| v (1 + 2v) of 1 for |x| v <= 1/2.  That adds at most
#    |x| e^x v (1 + 2v) |U_il U_jl| R_ij to the term, carried by the same S + 5
#    factors, and |x| e^x <= 1/e for x <= 0.  So, with C as in item 8, the
#    error is at most gamma_(S+5)(v) T_exp + C v (1 + 2v)(1 + gamma_(S+5)(v)) / e,
#    relative to the exact exp form of the float64 eigensystem.  The positive
#    rounding residue of a zero eigenvalue, near v, makes x and its share
#    negligible.
xs = sp.Symbol("x", nonpositive=True)
assert sp.maximum(-xs * sp.exp(xs), xs, sp.Interval(-sp.oo, 0)) == sp.exp(-1)
T_exp = sp.symbols("T_exp", positive=True)
gamma = lambda k: k * v / (1 - k * v)
entry_64 = gamma(S + 5) * T_exp + C * v * (1 + 2 * v) * (1 + gamma(S + 5)) / sp.E
print("9. float64 entry error <=", entry_64)

# 10. The two forms for a float64 eigensystem.  With e^x = 1 + expm1(x), the
#     exp form is R_ij sum_l U_il U_jl + R_ij sum_l U_il U_jl expm1(lambda_l t),
#     and the expm1 form is delta_ij + R_ij sum_l U_il U_jl expm1(lambda_l t).
#     They differ by Omega_ij = R_ij (U U^T)_ij - delta_ij, for every t, with
#     R_ii = 1.  Omega is zero for an orthonormal U; the float64 U of an
#     eigensolver is orthonormal only to its rounding, so Omega is a property
#     of the eigensystem, independent of t and of either engine.  Checked here
#     for S = 3 with symbolic U, pi and lambda.
n3 = 3
Us = sp.Matrix(n3, n3, lambda i, j: sp.Symbol(f"U{i}{j}"))
pis = [sp.Symbol(f"pi{i}", positive=True) for i in range(n3)]
lams = [sp.Symbol(f"lambda{i}") for i in range(n3)]
ts = sp.Symbol("t")
Rs = sp.Matrix(n3, n3, lambda i, j: sp.sqrt(pis[j]) / sp.sqrt(pis[i]))
for i in range(n3):
    for j in range(n3):
        exp_form = Rs[i, j] * sum(Us[i, l] * Us[j, l] * sp.exp(lams[l] * ts) for l in range(n3))
        expm1_form = (sp.KroneckerDelta(i, j) + Rs[i, j]
                      * sum(Us[i, l] * Us[j, l] * (sp.exp(lams[l] * ts) - 1) for l in range(n3)))
        omega = Rs[i, j] * (Us * Us.T)[i, j] - sp.KroneckerDelta(i, j)
        assert sp.simplify(exp_form - expm1_form - omega) == 0
print("10. exp form - expm1 form = R_ij (U U^T)_ij - delta_ij, for every t")

# 11. Omega computed in float64.  R_ij (U U^T)_ij - delta_ij is a sum of S
#     products of three factors (R_ij formed in float64 is one of them) and one
#     subtraction, so its computed value differs from Omega_ij by at most
#     gamma_(S+3)(v) (C_ij + delta_ij), with C_ij = R_ij sum_l |U_il U_jl|.
#     A comparison of the two engines adds |computed Omega_ij| and this bound.
omega_64 = gamma(S + 3) * (C + 1)
print("11. rounding of Omega_ij <=", omega_64)

# 12. The absolute term of expm1: each of at most 3N + 6 operations may flush
#     a subnormal value, an error of at most 2^-126 each, which the contracting
#     Horner chain and the scaling by 2^k (k <= 0) do not enlarge by more than 2.
#     For k = 1, |r| >= ln 2 - 1/2 and the result lies in [m1, 1], so no value
#     of the chain or the result is near the subnormal range.
A_x_value = 2 * (3 * N + 6) / sp.Integer(2)**126
print("12. A_x =", A_x_value, "<= 2^-119:", A_x_value <= sp.Rational(1, 2**119))
assert A_x_value <= sp.Rational(1, 2**119)

# 13. Site likelihoods under two sets of matrices.  Felsenstein's site
#     likelihood is a sum over the states of every node of pi_root times one
#     entry of the matrix of each edge times the tip values: a polynomial in
#     the entries, homogeneous of degree 2N for a rooted tree of N + 1 leaves
#     (2N edges), with nonnegative coefficients.  If every entry of the second
#     set is the first times (1 + delta), |delta| <= r < 1, the two likelihoods
#     differ by a factor in [(1 - r)^(2N), (1 + r)^(2N)], so their logs differ
#     by at most 2N log(1 / (1 - r)).  Checked here for three leaves (N = 2)
#     and two states, with symbolic entries and tip values.
n_s = 2
r_s = sp.Symbol("r", positive=True)
P1 = [sp.Matrix(n_s, n_s, lambda i, j: sp.Symbol(f"p{e}{i}{j}", nonnegative=True))
      for e in range(4)]
tips = [sp.Matrix(n_s, 1, lambda i, _: sp.Symbol(f"x{k}{i}", nonnegative=True))
        for k in range(3)]
pi_s = sp.Matrix(1, n_s, lambda _, i: sp.Symbol(f"q{i}", nonnegative=True))


def site(P):
    inner = (P[0] * tips[0]).multiply_elementwise(P[1] * tips[1])
    return (pi_s * (P[2] * inner).multiply_elementwise(P[3] * tips[2]))[0]


L1 = site(P1)
scale = sp.Symbol("s", positive=True)
assert sp.expand(site([scale * P for P in P1]) - scale**4 * L1) == 0
assert all(c >= 0 for c in sp.Poly(sp.expand(L1)).coeffs())
print("13. a three-leaf site likelihood is homogeneous of degree 2N = 4 in the "
      "entries, with nonnegative coefficients; log shift <= 2N log(1/(1 - r))")
