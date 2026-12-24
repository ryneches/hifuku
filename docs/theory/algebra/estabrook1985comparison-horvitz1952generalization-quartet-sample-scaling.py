"""How the number of sampled quartets must grow with the number of taxa.

A walker places a tree on a chart from N quartets drawn uniformly without
replacement from all Q = C(m, 4) quartets of m taxa.  This script derives
three sample-size rules and the dependence of their inputs on m.

  1. The mean of N of Q values drawn without replacement has variance
     sigma^2 (Q - N) / (N (Q - 1)), where sigma^2 is the variance of the Q
     values.
  2. A move that changes the terms of a share phi of the quartets moves a
     squared distance by a sample mean in which only the changed quartets are
     nonzero.  Its relative variance is (Q - N)/(N (Q - 1)) (1/phi_eff - 1),
     with phi_eff = phi/(1 + c^2) and c the coefficient of variation of the
     change over the changed quartets.  A relative precision eps needs
     N -> (1/phi_eff - 1)/eps^2 when Q is large.  To see the move at all with
     probability 1 - delta needs N >= ln(delta)/ln(1 - phi).
  3. The position error against the position on all quartets, for a fixed
     anchor triangle.  The triangle P_1, P_2, P_3 is held fixed, so lambda_0
     and L are constants.  In the program, the anchor distances are measured
     on the placement taxa of the gene, on the same sample as the distances
     of the tree, and this rule leaves out the sampling variation of the
     anchor distances.  The
     barycentric coordinates are lambda = lambda_0 - L Delta, with
     Delta = (e_2 - e_1, e_3 - e_1), e_j the squared distance to anchor j,
     and L = M A^-1 a matrix of the anchor triangle.  To first order, e_j on
     the sample is the sample mean of a fixed value y_jq per quartet: the
     Y_jq of the mean-length script, with (1 - rho) times it and rho times
     the linear change of the rate term H^2.  So lambda is the sample mean of
     w_q = lambda_0 - L (y_2q - y_1q, y_3q - y_1q), and coordinate i has
     standard deviation sigma_i sqrt((Q - N)/(N (Q - 1))), sigma_i^2 the
     variance of w_iq over all quartets.  The script also checks dJ/dx1 and
     dH^2/ds, which y_jq needs.  A cell of side h, resolved to h/z, needs
     N = Q B/(B + Q - 1) with B = (z sigma_i/h)^2.  If h is fixed, N does not
     grow with m.  If h is a fixed multiple of a move's step, B grows as
     1/phi^2.
     The first-order result is a floor on N as well as a rule.  Each scaled
     length is x_q = k c_q / s, with s a sample mean, so a squared distance
     on a sample is a smooth function of sample means: a ratio estimator.
     Its second-order term is a quadratic form (1/2) zeta^T H_i zeta in the
     deviations zeta of the sample means of four kinds of value per quartet:
     t_q / S - 1 of the tree and of each anchor, and the slope of J_q in
     ln x of each tree for each anchor.  If zeta is normal with covariance
     f^2 C, with f^2 = (Q - N)/(N (Q - 1)) and C the covariance of those
     values over all quartets, the root mean square of the second-order term
     of coordinate i is (1/2) f^2 R_i, with
     R_i^2 = (tr H_i C)^2 + 2 tr(H_i C H_i C).  Against the first-order error
     sigma_i f, its share is f R_i/(2 sigma_i), which grows as N falls.  A
     share of at most eps needs N >= Q B/(B + Q - 1) with
     B = (R_i/(2 eps sigma_i))^2.  eps is a declared tolerance, not derived.
     For normal zeta the two terms are uncorrelated, so at a share s the
     error is larger than the first-order error by sqrt(1 + s^2).  A size
     set by the whole error would be larger by a factor of about 1 + s^2.
     When sigma_i = 0, the bound is (1/2) f^2 R_i <= eps h instead.
  4. An interchange across an edge with subtrees of a, b, c and e leaves, which
     exchanges the subtrees of b and c leaves, changes the type of a b c e
     quartets.  It also changes the central length of every quartet whose
     central path gains or loses the edge.  The two sets together hold
         S = C(a+b,2) C(c+e,2) + C(a+c,2) C(b+e,2)
             - 2 [C(a,2) C(e,2) + a b c e + C(b,2) C(c,2)] + a b c e
     quartets.  The smallest S over all splits of m is (m - 3)^2, at
     a = b = c = 1, so every interchange changes a share of at least about
     24/m^2.  On a complete balanced tree the interchange at an edge above a
     cherry changes 2 m^2 - 15 m + 29 quartets, a share near 48/m^2.  On a
     caterpillar, the interchange that keeps the larger pair of subtrees
     together changes (k - 1)(m - 3)(m - k - 1), a share near 24 u (1 - u)/m
     with u = k/m.  The other interchange at the same edge changes a share
     near 6 u^2 (1 - u)^2, which does not fall with m.
  5. A slide of the length of an internal edge changes the central length of
     C(a+b,2) C(c+e,2) quartets.  A slide of a pendant edge changes no central
     length.

phi_eff lies between the share of changed quartets that change type and the
share S/Q, depending on how large a change of length is against a change of
type.  With phi_eff between about 1/m^2 and a constant, rule 2 needs N of
order m^2 at most, and rule 3 with a cell tied to the step needs N of order
m^4 at most, which is a fixed share of Q.  The rule for a fixed cell does not
grow with m.  sigma, sigma_i, c, z, R_i and eps are not fixed by the theory;
they are free symbols here.  The normal form of zeta is the limit of the
sample means of a large sample, as N and Q - N grow, when each kind of value
meets the Lindeberg condition of Hajek (1960); at a small N it is an
approximation.
sigma_i and R_i depend on the tree, the anchors and their quartets.  A
program can estimate them from a sample, which this script does not do.

The denominator s of the tree-scaled length, the mean total quartet length,
is a mean over the quartets of the sample, for each of the two trees
compared, so a sampled J_q is not a fixed value per quartet: it depends on
the sample through both trees' s.  To first order, the sampled d^2 is the
sample mean of a fixed value per quartet,
Y_q = J_q - beta_1 (t1_q / S1 - 1) - beta_2 (t2_q / S2 - 1), with t_q the
total length of the quartet tree, S_i tree i's mean of t_q over all quartets
and beta_i the mean over all quartets of x_iq dJ_q/dx_i
(lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py
section 5).  So rules 1 to 3 hold to first order with sigma the spread of Y in
place of J.  A move that changes any edge length also changes s, and so the
x of every quartet.  The share of that common change in a step is the R of
section 3 of the same script.  The counts of rules 4 and 5 do not include
it.

Ref: horvitz1952generalization (p. 671: estimator and sampling variance under
simple random sampling without replacement, from formulas (6) and (8)).
Ref: hajek1960limiting (formula (1.5): the variance of a sample sum without
replacement; Theorem 3.1: the limiting normal distribution of that sum as N
and Q - N grow, if and only if the Lindeberg condition (3.2) holds;
Remark 3.2: the limiting normal distribution of a vector of such sums).
Ref: isserlis1918formula (formulas (5) and (6): the odd product moments of a
normal distribution are zero, and an even one is the sum over all pairings of
the products of the pair correlations, so q_4 = 3).
Ref: estabrook1985comparison (quartet types; the quartets an interchange changes).
The count a b c e of quartets that change type and the bound (1 - K/Q)^N are
derived in estabrook1985comparison-quartet-chart-placement.py.
"""
import itertools

import sympy as sp

# ---------------------------------------------------------------------------
# 1. Variance of the mean of a sample drawn without replacement.
#
# Horvitz and Thompson (p. 671) give, for simple random sampling of n of N
# elements, V(T) = N (N - n)/(n (N - 1)) sum_i (X_i - T/N)^2 for the estimated
# total T.  Divided by N^2, the estimated mean has variance
#     sigma^2 (Q - N)/(N (Q - 1)),   sigma^2 = (1/Q) sum_i (X_i - Xbar)^2,
# in the notation here (Q elements, N drawn).  Check by enumeration of every
# sample of a small population with symbolic values.
Qs, Ns = 6, 3
X = sp.symbols(f"x0:{Qs}")
xbar = sum(X) / Qs
sigma2 = sum((xi - xbar) ** 2 for xi in X) / Qs
samples = list(itertools.combinations(range(Qs), Ns))
var_mean = sum((sum(X[i] for i in s) / Ns - xbar) ** 2 for s in samples) / len(samples)
assert sp.expand(var_mean - sigma2 * sp.Rational(Qs - Ns, Ns * (Qs - 1))) == 0
print("1. Var(mean of N of Q, without replacement) = sigma^2 (Q-N)/(N (Q-1))  [OK]")

# ---------------------------------------------------------------------------
# 2. The step of one move on a fixed sample.
#
# On a fixed sample, the change of a squared distance under one move is the
# mean over the sample of delta_q = J_q(T', A) - J_q(T, A).  delta_q = 0 off
# the K changed quartets.  Over the changed ones, let delta have mean mu and
# variance v, so c^2 = v/mu^2.  Over all Q quartets:
#     mean = phi mu,   variance = phi (v + mu^2) - (phi mu)^2.
phi, mu, v, c, eps, delta = sp.symbols("phi mu v c epsilon delta", positive=True)
Q, N = sp.symbols("Q N", positive=True)
pop_mean = phi * mu
pop_var = phi * (v + mu ** 2) - pop_mean ** 2

# Check the population moments on a population of Q values, K equal to
# symbolic changed values and the rest zero.
Kc, Qc = 3, 8
d = sp.symbols(f"d0:{Kc}")
vals = list(d) + [0] * (Qc - Kc)
m1 = sum(vals) / Qc
m2 = sum(t ** 2 for t in vals) / Qc - m1 ** 2
mu_c = sum(d) / Kc
v_c = sum((t - mu_c) ** 2 for t in d) / Kc
phi_c = sp.Rational(Kc, Qc)
assert sp.expand(m1 - phi_c * mu_c) == 0
assert sp.expand(m2 - (phi_c * (v_c + mu_c ** 2) - (phi_c * mu_c) ** 2)) == 0

phi_eff = phi / (1 + v / mu ** 2)
rel_var = sp.simplify((Q - N) / (N * (Q - 1)) * pop_var / pop_mean ** 2)
assert sp.simplify(rel_var - (Q - N) / (N * (Q - 1)) * (1 / phi_eff - 1)) == 0
print("2. Relative variance of the step = (Q-N)/(N (Q-1)) (1/phi_eff - 1), "
      "phi_eff = phi/(1 + c^2)  [OK]")

A = 1 / phi_eff - 1
N_step = sp.solve(sp.Eq((Q - N) / (N * (Q - 1)) * A, eps ** 2), N)[0]
assert sp.simplify(N_step - Q * A / (A + eps ** 2 * (Q - 1))) == 0
assert sp.simplify(sp.limit(N_step, Q, sp.oo) - A / eps ** 2) == 0
print("   N for relative precision eps: Q A/(A + eps^2 (Q-1)), A = 1/phi_eff - 1; "
      "-> A/eps^2 as Q -> oo  [OK]")

# Two kinds of change: a share w of the changed quartets change type, with
# change D_t; the rest change length only, with change D_l.  Then
# phi_eff = phi (E delta)^2 / E delta^2 runs from w phi (D_l -> 0) to phi
# (D_l = D_t).
w, Dt, Dl = sp.symbols("w D_t D_l", positive=True)
phi_eff_two = phi * (w * Dt + (1 - w) * Dl) ** 2 / (w * Dt ** 2 + (1 - w) * Dl ** 2)
assert sp.simplify(phi_eff_two.subs(Dl, 0) - w * phi) == 0
assert sp.simplify(phi_eff_two.subs(Dl, Dt) - phi) == 0
print("   two kinds of change: phi_eff runs from (type share) to (changed share)  [OK]")

# Visibility: (1 - phi)^N <= delta  <=>  N >= ln(delta)/ln(1 - phi), and
# ln(delta)/ln(1 - phi) -> ln(1/delta)/phi as phi -> 0.
N_see = sp.log(delta) / sp.log(1 - phi)
assert sp.simplify(sp.limit(N_see * phi, phi, 0) - sp.log(1 / delta)) == 0
print("   N to see the move with probability 1 - delta: ln(delta)/ln(1-phi) "
      "~ ln(1/delta)/phi  [OK]")

# ---------------------------------------------------------------------------
# 3. Position error against the position on all quartets, for a fixed
#    triangle.
#
# The vertices P_1, P_2, P_3 are fixed symbols here, so lambda_0 and L do not
# depend on the sample.  A triangle built on the same sample has its own
# sampling variation, which this section does not include.
#
# (a) The barycentric coordinates are affine in the differences of squared
#     distances.  anchor_triangle.barycentric_from_squared solves
#         2 (P_j - P_1) . X = |P_j|^2 - |P_1|^2 - Delta_j,   j = 2, 3,
#     with Delta = (e_2 - e_1, e_3 - e_1) and e_j the squared distance to
#     anchor j, and then lambda = M (X - P_3), M the inverse of
#     [P_1 - P_3, P_2 - P_3].  So lambda = lambda_0 - L Delta with
#     L = M A^-1 and A the matrix of the system.  The check computes the
#     Jacobian of the solved coordinates.
px = sp.symbols("q1x q1y q2x q2y q3x q3y", real=True)
V1, V2, V3 = (sp.Matrix([px[0], px[1]]), sp.Matrix([px[2], px[3]]),
              sp.Matrix([px[4], px[5]]))
D2, D3 = sp.symbols("Delta2 Delta3", real=True)
Asys = sp.Matrix([[2 * (V2 - V1).T], [2 * (V3 - V1).T]])
rhs = sp.Matrix([V2.dot(V2) - V1.dot(V1) - D2, V3.dot(V3) - V1.dot(V1) - D3])
Xpos = Asys.inv() * rhs
Mbary = sp.Matrix.hstack(V1 - V3, V2 - V3).inv()
lam = Mbary * (Xpos - V3)
L = Mbary * Asys.inv()
jac = lam.jacobian([D2, D3])
assert sp.simplify(jac + L) == sp.zeros(2, 2)
assert sp.simplify(lam.jacobian([D2, D3]).diff(D2)) == sp.zeros(2, 2)
print("3a. lambda = lambda_0 - M A^-1 Delta, affine in Delta  [OK]")

# (b) The derivative of a quartet's divergence in the first tree's scaled
#     length.  With pi_1 = pi(x1, tau1), m = (pi_1 + pi_2)/2 and J in bits,
#         dJ/dx1 = sum_t (d pi_1t / dx1) (1/2) log2(pi_1t / m_t),
#     d pi_1t/dx1 = (2/3) e^-x1 for t = tau1 and -(1/3) e^-x1 otherwise.  The
#     check differentiates J and compares it with the formula at two points,
#     for two pairs of types: equal types and different types.  The other
#     pairs are the same as these two under a relabeling of the types.
xa, xb = sp.symbols("x_a x_b", positive=True)
LN2 = sp.log(2)


def fq(v):
    return 1 - sp.Rational(2, 3) * sp.exp(-v)


def dist(v, tau):
    return [fq(v) if t_ == tau else (1 - fq(v)) / 2 for t_ in range(3)]


def h_bits(p_):
    return -sum(pk * sp.log(pk) for pk in p_) / LN2


def jsd(p_, q_):
    m_ = [(u_ + w_) / 2 for u_, w_ in zip(p_, q_)]
    return h_bits(m_) - (h_bits(p_) + h_bits(q_)) / 2


for tau_a, tau_b in ((0, 0), (0, 1)):
    pa, pb = dist(xa, tau_a), dist(xb, tau_b)
    mm = [(u_ + w_) / 2 for u_, w_ in zip(pa, pb)]
    claim = sum(sp.diff(pa[t_], xa) * sp.log(pa[t_] / mm[t_]) / (2 * LN2)
                for t_ in range(3))
    for xv, yv in ((sp.Rational(1, 2), sp.Rational(3, 2)), (2, sp.Rational(1, 5))):
        got = sp.diff(jsd(pa, pb), xa).subs({xa: xv, xb: yv})
        assert abs(sp.N(got - claim.subs({xa: xv, xb: yv}), 30)) < 1e-25
print("3b. dJ/dx1 = sum_t (d pi_1t/dx1) (1/2) log2(pi_1t/m_t), at two points "
      "for equal and for different types  [OK]")

# (c) The rate term to first order.  H^2(a, b) = (sqrt(a) - sqrt(b))^2/(a + b)
#     with a = s_T and b = s_A, each a sample mean of t_q.  Its first-order
#     change is h_a (s_T - S_T) + h_b (s_A - S_A), which is the sample mean of
#     h_a (tT_q - S_T) + h_b (tA_q - S_A), with
#         h_a = dH^2/da = -b (b - a) / (sqrt(a b) (a + b)^2)
#     and h_b the same with a and b exchanged.
sa, sb = sp.symbols("a b", positive=True)
H2 = (sp.sqrt(sa) - sp.sqrt(sb)) ** 2 / (sa + sb)
assert sp.simplify(sp.diff(H2, sa) + sb * (sb - sa) / (sp.sqrt(sa * sb) * (sa + sb) ** 2)) == 0
assert sp.simplify(sp.diff(H2, sb) + sa * (sa - sb) / (sp.sqrt(sa * sb) * (sa + sb) ** 2)) == 0
print("3c. dH^2/da = -b (b - a)/(sqrt(a b) (a + b)^2), and the same with a, b "
      "exchanged  [OK]")

# (d) The position is a sample mean of a fixed vector per quartet.  To first
#     order, the squared distance e_j to anchor j on the sample is the sample
#     mean of
#         y_jq = (1 - rho) Y_jq + rho (h_a,j (tT_q - S_T) + h_b,j (tA_jq - S_Aj)),
#     with Y_jq of lin1991divergence-higham2002accuracy-quartet-mean-length-
#     sensitivity.py section 5 (constants left out: they do not change a
#     variance).  Delta is then the sample mean of
#     D_q = (y_2q - y_1q, y_3q - y_1q), and by (a) lambda is the sample mean of
#     w_q = lambda_0 - L D_q, with lambda_0 and L fixed by the triangle.  The
#     check: on a symbolic population, the mean of an affine map of D_q is
#     that map of the mean of D_q.
Pn = 4
ys = [[sp.Symbol(f"y{j}_{q_}") for q_ in range(Pn)] for j in range(3)]
Lm = sp.Matrix(2, 2, sp.symbols("L0:4"))
l0 = sp.Matrix(sp.symbols("l0_1 l0_2"))
Dq = [sp.Matrix([ys[1][q_] - ys[0][q_], ys[2][q_] - ys[0][q_]]) for q_ in range(Pn)]
w = [l0 - Lm * Dq[q_] for q_ in range(Pn)]
mean_w = sum(w, sp.zeros(2, 1)) / Pn
mean_D = sum(Dq, sp.zeros(2, 1)) / Pn
assert sp.simplify(mean_w - (l0 - Lm * mean_D)) == sp.zeros(2, 1)
print("3d. the mean of an affine map of D_q is that map of the mean of D_q, so "
      "lambda on a sample is the sample mean of w_q = lambda_0 - L D_q  [OK]")

# (e) The position error and the sample size for a cell.  By section 1 each
#     coordinate lambda_i has standard deviation
#         sigma_i sqrt((Q - N)/(N (Q - 1))),
#     sigma_i^2 the variance of w_iq over all Q quartets.  A cell of side h,
#     resolved to h/z, needs N = Q B/(B + Q - 1) with B = (z sigma_i/h)^2.
#     If h is fixed, N does not grow with m.
sigma, h, z, kappa = sp.symbols("sigma_i h z kappa", positive=True)
B = (z * sigma / h) ** 2
N_pos = sp.solve(sp.Eq(sigma * sp.sqrt((Q - N) / (N * (Q - 1))), h / z), N)[0]
assert sp.simplify(N_pos - Q * B / (B + Q - 1)) == 0
assert sp.simplify(sp.limit(N_pos, Q, sp.oo) - B) == 0
print("3e. N for position error h/z: Q B/(B + Q - 1), B = (z sigma_i/h)^2; "
      "-> B, free of m, for fixed h  [OK]")

# A cell that is a multiple kappa of a step: h = kappa phi mu.
B_step = B.subs(h, kappa * phi * mu)
assert sp.simplify(B_step * phi ** 2 - (z * sigma / (kappa * mu)) ** 2) == 0
print("   with h = kappa phi mu, B is proportional to 1/phi^2  [OK]")

# (f) The second derivatives of a quartet's divergence in ln x.  With
#     l = ln x, p_t = pi_1t, q_t = pi_2t, m = (p + q)/2 and J in bits,
#         dJ/dp_t = (1/2) log2(p_t/m_t),
#         d2J/dp_t^2 = (1/(2 ln 2)) (1/p_t - 1/(2 m_t)),
#         d2J/dp_t dq_t = -1/(4 ln 2 m_t),
#     and J has no cross term between two types.  With p' = dp/dl = x dp/dx
#     and p'' = d2p/dl2 = x dp/dx + x^2 d2p/dx2,
#         d2J/dl1^2 = sum_t [d2J/dp_t^2 p_t'^2 + dJ/dp_t p_t''],
#         d2J/dl1 dl2 = sum_t d2J/dp_t dq_t p_t' q_t'.
#     The second derivative of pi in x is -1 times the first, so
#     p'' = x (1 - x) dp/dx.  The check differentiates J in l1 and l2 and
#     compares it with the formulas at two points, for equal types and for
#     different types.
la, lb = sp.symbols("l_a l_b", real=True)
for tau_a, tau_b in ((0, 0), (0, 1)):
    pa = dist(sp.exp(la), tau_a)
    pb = dist(sp.exp(lb), tau_b)
    mm = [(u_ + w_) / 2 for u_, w_ in zip(pa, pb)]
    dpa = [sp.diff(pa[t_], la) for t_ in range(3)]
    dpb = [sp.diff(pb[t_], lb) for t_ in range(3)]
    d2pa = [sp.diff(pa[t_], la, 2) for t_ in range(3)]
    xa_ = sp.exp(la)
    for t_ in range(3):
        dpdx = sp.diff(dist(xa, tau_a)[t_], xa).subs(xa, xa_)
        assert sp.simplify(d2pa[t_] - xa_ * (1 - xa_) * dpdx) == 0
    hess_aa = sum(((1 / pa[t_] - 1 / (2 * mm[t_])) / (2 * LN2)) * dpa[t_] ** 2
                  + sp.log(pa[t_] / mm[t_]) / (2 * LN2) * d2pa[t_]
                  for t_ in range(3))
    hess_ab = sum(-dpa[t_] * dpb[t_] / (4 * LN2 * mm[t_]) for t_ in range(3))
    jj = jsd(pa, pb)
    for lv, mv in ((sp.Rational(-1, 2), sp.Rational(1, 3)), (1, sp.Rational(-3, 2))):
        at = {la: lv, lb: mv}
        got_aa = sp.diff(jj, la, 2).subs(at)
        got_ab = sp.diff(jj, la, lb).subs(at)
        assert abs(sp.N(got_aa - hess_aa.subs(at), 30)) < 1e-25
        assert abs(sp.N(got_ab - hess_ab.subs(at), 30)) < 1e-25
print("3f. d2J/dl^2 and d2J/dl1 dl2 in l = ln x, at two points for equal and "
      "for different types  [OK]")

# (g) The second derivatives of the rate term H^2(a, b).
H2aa = -sp.sqrt(sb) * (3 * sa ** 2 - 6 * sa * sb - sb ** 2) / (
    2 * sa ** sp.Rational(3, 2) * (sa + sb) ** 3)
H2ab = (sa ** 2 - 6 * sa * sb + sb ** 2) / (2 * sp.sqrt(sa * sb) * (sa + sb) ** 3)
H2bb = sp.sqrt(sa) * (sa ** 2 + 6 * sa * sb - 3 * sb ** 2) / (
    2 * sb ** sp.Rational(3, 2) * (sa + sb) ** 3)
assert sp.simplify(sp.diff(H2, sa, 2) - H2aa) == 0
assert sp.simplify(sp.diff(H2, sa, sb) - H2ab) == 0
assert sp.simplify(sp.diff(H2, sb, 2) - H2bb) == 0
print("3g. d2H^2/da^2, d2H^2/da db and d2H^2/db^2 as stated  [OK]")

# (h) The second-order term of a squared distance on a sample.  For the tree
#     T and anchor A, let u = s/S - 1 on the sample for each tree, with s the
#     sample mean of t_q.  Then x_q = k c_q/s, so l_q moves by
#     v = -ln(1 + u) for every quartet of the tree.  By Taylor's theorem for
#     each quartet,
#         mean_s J_q(l_T + v_T, l_A + v_A) = mean_s J
#             + (beta_T + dg_T) v_T + (beta_A + dg_A) v_A
#             + (1/2) a_TT v_T^2 + a_TA v_T v_A + (1/2) a_AA v_A^2 + ...,
#     with g the slope of J_q in l, beta its mean over all quartets and dg the
#     deviation of its sample mean, and a the mean over all quartets of the
#     second derivatives of (f).  The deviation of the sample mean of a
#     second derivative multiplies v^2, so it is of third order.  The
#     squared distance is e = (1 - rho) mean_s J + rho H^2(s_T, s_A).  So, in
#     zeta = (u_T, u_A, dg_T, dg_A), the second-order term of e is
#     (1/2) zeta^T E zeta, with
#         E[u_T, u_T] = (1 - rho)(a_TT + beta_T) + rho S_T^2 H2_aa,
#         E[u_A, u_A] = (1 - rho)(a_AA + beta_A) + rho S_A^2 H2_bb,
#         E[u_T, u_A] = (1 - rho) a_TA + rho S_T S_A H2_ab,
#         E[u_T, dg_T] = E[u_A, dg_A] = -(1 - rho),
#     and zero elsewhere.  The check expands e along t zeta and compares the
#     coefficient of t^2 with (1/2) zeta^T E zeta.
tt_ = sp.symbols("t")
uT, uA, gT, gA = sp.symbols("u_T u_A dg_T dg_A", real=True)
bT, bA, aTT, aTA, aAA, Jbar = sp.symbols("beta_T beta_A a_TT a_TA a_AA Jbar",
                                         real=True)
ST, SA, rho_ = sp.symbols("S_T S_A rho", positive=True)


def v_of(u_):
    return -sp.log(1 + u_)


vT, vA = v_of(tt_ * uT), v_of(tt_ * uA)
shape_e = (Jbar + (bT + tt_ * gT) * vT + (bA + tt_ * gA) * vA
           + aTT * vT ** 2 / 2 + aTA * vT * vA + aAA * vA ** 2 / 2)
rate_e = H2.subs({sa: ST * (1 + tt_ * uT), sb: SA * (1 + tt_ * uA)})
e_full = (1 - rho_) * shape_e + rho_ * rate_e
second = sp.series(e_full, tt_, 0, 3).removeO().coeff(tt_, 2)
at_S = {sa: ST, sb: SA}
Emat = sp.zeros(4, 4)
Emat[0, 0] = (1 - rho_) * (aTT + bT) + rho_ * ST ** 2 * H2aa.subs(at_S)
Emat[1, 1] = (1 - rho_) * (aAA + bA) + rho_ * SA ** 2 * H2bb.subs(at_S)
Emat[0, 1] = Emat[1, 0] = (1 - rho_) * aTA + rho_ * ST * SA * H2ab.subs(at_S)
Emat[0, 2] = Emat[2, 0] = -(1 - rho_)
Emat[1, 3] = Emat[3, 1] = -(1 - rho_)
zeta = sp.Matrix([uT, uA, gT, gA])
assert sp.simplify(second - (zeta.T * Emat * zeta)[0, 0] / 2) == 0
print("3h. the second-order term of a squared distance is (1/2) zeta^T E zeta, "
      "E as stated  [OK]")

# (i) The mean square of a quadratic form in a normal vector.  For zeta
#     normal with mean zero and covariance Sigma, and H symmetric,
#         E[((1/2) zeta^T H zeta)^2] = (1/4) ((tr H Sigma)^2
#                                             + 2 tr(H Sigma H Sigma)).
#     The mean (1/2) tr(H Sigma) is in this mean square: the second-order
#     term moves the expected position as well as spreading it.  The check
#     writes zeta = A z with z three independent standard normal values and
#     takes the expectation with E z^2 = 1, E z^4 = 3 and every odd moment
#     zero (Isserlis 1918, formulas (5) and (6)).
dim = 3
Az = sp.Matrix(dim, dim, sp.symbols(f"A0:{dim * dim}", real=True))
hs = sp.symbols(f"H0:{dim * (dim + 1) // 2}", real=True)
Hq = sp.zeros(dim, dim)
it_ = iter(hs)
for i_ in range(dim):
    for j_ in range(i_, dim):
        Hq[i_, j_] = Hq[j_, i_] = next(it_)
zs = sp.symbols(f"z0:{dim}", real=True)
zeta3 = Az * sp.Matrix(zs)
moments = {0: 1, 1: 0, 2: 1, 3: 0, 4: 3}


def normal_expect(poly):
    """E of a polynomial in independent standard normal z, up to degree 4."""
    total = 0
    for term in sp.Add.make_args(sp.expand(poly)):
        powers = sp.Poly(term, *zs).monoms()[0]
        coeff = term / sp.prod([z_ ** p_ for z_, p_ in zip(zs, powers)])
        total += coeff * sp.prod([moments[p_] for p_ in powers])
    return total


quad = (zeta3.T * Hq * zeta3)[0, 0] / 2
expect = normal_expect(quad ** 2)
Sig = Az * Az.T
claim = ((Hq * Sig).trace() ** 2 + 2 * (Hq * Sig * Hq * Sig).trace()) / 4
assert sp.expand(expect - claim) == 0
print("3i. E[((1/2) zeta^T H zeta)^2] = ((tr H Sigma)^2 + 2 tr(H Sigma H Sigma))/4 "
      "for normal zeta, checked for dim 3  [OK]")

# (j) The floor on N.  For coordinate i, lambda_i = lambda_0 - L Delta, so
#     its second-order term is (1/2) zeta^T H_i zeta with
#     H_i = -sum_k L_ik (E_(k+1) - E_1), E_j the matrix of (h) for anchor j in
#     the zeta of all four trees.  With Sigma = f^2 C, by (i) its root mean
#     square is (1/2) f^2 R_i, R_i^2 = (tr H_i C)^2 + 2 tr(H_i C H_i C).  Its
#     share of the first-order error sigma_i f is f R_i/(2 sigma_i), which
#     rises as f rises.  f falls as N rises (for Q > 1), so the share rises
#     as N falls.  A share of at most eps holds when N >= Q B/(B + Q - 1)
#     with B = (R_i/(2 eps sigma_i))^2, the form of (e).
#     When sigma_i = 0 the share has no meaning.  The bound is then on the
#     second-order term against the cell: (1/2) f^2 R_i <= eps h, so
#     f <= sqrt(2 eps h/R_i), which is (e) with sigma = 1 and a cell of
#     sqrt(2 eps h/R_i).
Rs, epsn, fs = sp.symbols("R_i epsilon_2 f", positive=True)
share = (fs ** 2 * Rs / 2) / (sigma * fs)
assert sp.simplify(share - fs * Rs / (2 * sigma)) == 0
assert sp.diff(share, fs).is_positive
p_ = sp.symbols("p", positive=True)
f2N = ((Q - N) / (N * (Q - 1))).subs(Q, 1 + p_)
assert sp.simplify(sp.diff(f2N, N) + (1 + p_) / (N ** 2 * p_)) == 0
assert (-(1 + p_) / (N ** 2 * p_)).is_negative
fN = sp.sqrt((Q - N) / (N * (Q - 1)))
N_floor = sp.solve(sp.Eq(fN * Rs / (2 * sigma), epsn), N)[0]
B_floor = (Rs / (2 * epsn * sigma)) ** 2
assert sp.simplify(N_floor - Q * B_floor / (B_floor + Q - 1)) == 0
f_zero = sp.solve(sp.Eq(fs ** 2 * Rs / 2, epsn * h), fs)[0]
assert sp.simplify(f_zero - sp.sqrt(2 * epsn * h / Rs)) == 0
print("3j. f falls as N rises; the second-order share f R_i/(2 sigma_i) rises "
      "as N falls; a share of at most eps needs N = Q B/(B + Q - 1), "
      "B = (R_i/(2 eps sigma_i))^2; for sigma_i = 0, f <= sqrt(2 eps h/R_i)  [OK]")

# (k) What the share changes.  For normal zeta the first-order term a^T zeta
#     and the second-order term (1/2) zeta^T H zeta are uncorrelated, because
#     every third moment of z is zero (Isserlis 1918, formula (5)).  So the
#     mean square of the position error is
#     sigma_i^2 f^2 + (1/4) f^4 R_i^2 = sigma_i^2 f^2 (1 + s^2),
#     with s the share of (j).  At a share s the error exceeds the
#     first-order error by a factor sqrt(1 + s^2).  If N_g were set by the
#     whole error, f^2 would solve sigma^2 F + R^2 F^2/4 = h^2.  Against the
#     first-order F_1 = h^2/sigma^2,
#         F/F_1 = (sqrt(1 + 4 s_1^2) - 1)/(2 s_1^2) = 1 - s_1^2 + O(s_1^4),
#     with s_1 = h R/(2 sigma^2) the share at the first-order size.  So
#     N_g, which goes as 1/f^2 when N is small against Q, would be larger
#     by a factor of about 1 + s_1^2.
avec = sp.Matrix(sp.symbols(f"a0:{dim}", real=True))
assert sp.expand(normal_expect((avec.T * zeta3)[0, 0] * quad)) == 0
s_ = sp.symbols("s", positive=True)
total_ms = sigma ** 2 * fs ** 2 + fs ** 4 * Rs ** 2 / 4
assert sp.simplify(total_ms.subs(Rs, 2 * s_ * sigma / fs)
                   - sigma ** 2 * fs ** 2 * (1 + s_ ** 2)) == 0
Fv = sp.symbols("F", positive=True)
F_root = [r for r in sp.solve(sp.Eq(sigma ** 2 * Fv + Rs ** 2 * Fv ** 2 / 4,
                                    h ** 2), Fv)
          if sp.simplify(r.subs({sigma: 1, Rs: 1, h: 1})).is_positive][0]
s1 = sp.symbols("s_1", positive=True)
ratio = sp.simplify((F_root / (h ** 2 / sigma ** 2)).subs(
    Rs, 2 * s1 * sigma ** 2 / h))
assert sp.simplify(ratio - (sp.sqrt(1 + 4 * s1 ** 2) - 1) / (2 * s1 ** 2)) == 0
assert sp.simplify(sp.series(ratio, s1, 0, 4).removeO() - (1 - s1 ** 2)) == 0
print("3k. the first- and second-order terms are uncorrelated for normal zeta; "
      "the error is sigma f sqrt(1 + s^2); the f^2 that matches the cell with "
      "the whole error is F_1 (1 - s_1^2 + ...)  [OK]")

# ---------------------------------------------------------------------------
# 4. The quartets one interchange changes.
#
# The edge separates the subtrees A, B (one side) from C, E (other side); the
# interchange exchanges B and C.  A quartet with n_A, n_B, n_C, n_E leaves in
# the four subtrees has the edge on its central path before the move exactly
# when n_A + n_B = 2, and after it exactly when n_A + n_C = 2
# (test_quartet.test_nni_changes_the_quartets_of_its_edge checks this on
# trees by enumeration of every quartet).  A quartet in both sets keeps its
# central path, except (1, 1, 1, 1), which changes type.  So the changed set
# is the symmetric difference of the two sets, plus the a b c e quartets that
# change type.
a, b, ce_, e = sp.symbols("a b c e", positive=True)


def C2(x):
    return x * (x - 1) / 2


S = (C2(a + b) * C2(ce_ + e) + C2(a + ce_) * C2(b + e)
     - 2 * (C2(a) * C2(e) + a * b * ce_ * e + C2(b) * C2(ce_)) + a * b * ce_ * e)
count = 0
for nA, nB, nC, nE in itertools.product(range(5), repeat=4):
    if nA + nB + nC + nE != 4:
        continue
    before, after = nA + nB == 2, nA + nC == 2
    if before != after or (nA, nB, nC, nE) == (1, 1, 1, 1):
        count += (sp.binomial(a, nA) * sp.binomial(b, nB)
                  * sp.binomial(ce_, nC) * sp.binomial(e, nE))
assert sp.expand(sp.expand_func(count) - S) == 0
print("4. Quartets changed by one interchange: S(a, b, c, e) as stated  [OK]")


def S_int(a_, b_, c_, e_):
    return int(S.subs({a: a_, b: b_, ce_: c_, e: e_}))


# The smallest S over all splits a + b + c + e = m with every part >= 1.
# Checked by enumeration of every split for the sizes below; not proved here.
m = sp.symbols("m", positive=True)
assert sp.expand(S.subs({a: 1, b: 1, ce_: 1, e: m - 3}) - (m - 3) ** 2) == 0
for mm in (8, 13, 20, 31):
    smallest = min(S_int(x, y, w_, mm - x - y - w_)
                   for x in range(1, mm) for y in range(1, mm) for w_ in range(1, mm)
                   if mm - x - y - w_ >= 1)
    assert smallest == (mm - 3) ** 2
q_all = sp.expand_func(sp.binomial(m, 4))
assert sp.limit((m - 3) ** 2 / q_all * m ** 2, m, sp.oo) == 24
print("   smallest S = (m - 3)^2 at a = b = c = 1 (checked for m = 8, 13, 20, 31); "
      "share ~ 24/m^2  [OK]")

# Complete balanced tree: the edge above a cherry has a = b = 1, a sibling
# clade of c = 2 and e = m - 4.
S_bal = sp.expand(S.subs({a: 1, b: 1, ce_: 2, e: m - 4}))
assert sp.expand(S_bal - (2 * m ** 2 - 15 * m + 29)) == 0
assert sp.limit(S_bal / q_all * m ** 2, m, sp.oo) == 48
print("   balanced, edge above a cherry: 2 m^2 - 15 m + 29, share ~ 48/m^2  [OK]")

# Caterpillar: the edge after spine position k has subtrees of k - 1 and 1
# leaves on one side and 1 and m - k - 1 on the other.
k, u = sp.symbols("k u", positive=True)
S_cat_keep = sp.factor(sp.expand(S.subs({a: k - 1, b: 1, ce_: 1, e: m - k - 1})))
assert sp.expand(S_cat_keep - (k - 1) * (m - 3) * (m - k - 1)) == 0
lead_keep = sp.limit((S_cat_keep / q_all).subs(k, u * m) * m, m, sp.oo)
assert sp.simplify(lead_keep - 24 * u * (1 - u)) == 0
S_cat_swap = sp.expand(S.subs({a: 1, b: k - 1, ce_: 1, e: m - k - 1}))
lead_swap = sp.limit((S_cat_swap / q_all).subs(k, u * m), m, sp.oo)
assert sp.simplify(lead_swap - 6 * u ** 2 * (1 - u) ** 2) == 0
print("   caterpillar: (k-1)(m-3)(m-k-1), share ~ 24 u (1-u)/m; the other "
      "interchange ~ 6 u^2 (1-u)^2  [OK]")

# ---------------------------------------------------------------------------
# 5. Slides.  A change of the length of an internal edge changes the central
# length of the quartets whose central path holds the edge, n_A + n_B = 2.
count_slide = sum(sp.binomial(a, nA) * sp.binomial(b, nB)
                  * sp.binomial(ce_, nC) * sp.binomial(e, nE)
                  for nA, nB, nC, nE in itertools.product(range(5), repeat=4)
                  if nA + nB + nC + nE == 4 and nA + nB == 2)
assert sp.expand(sp.expand_func(count_slide) - C2(a + b) * C2(ce_ + e)) == 0
print("5. A slide of an internal edge changes C(a+b,2) C(c+e,2) central lengths  [OK]")

# ---------------------------------------------------------------------------
# The rules at the smallest share.  Rule 2 needs N ~ 1/phi_eff and rule 3 with
# a cell tied to the step needs B ~ 1/phi^2.  With phi of order 1/m^2, these
# are of order m^2 and m^4, and m^4 is a fixed multiple of Q = C(m, 4).
share_min = 24 / m ** 2
assert sp.limit((1 / share_min) / m ** 2, m, sp.oo) == sp.Rational(1, 24)
assert sp.limit((1 / share_min ** 2) / q_all, m, sp.oo) == sp.Rational(1, 24)
print("   at the smallest share: rule 2 ~ m^2/24, rule 3 with a step-sized cell "
      "~ Q/24 for each unit of B phi^2  [OK]")
