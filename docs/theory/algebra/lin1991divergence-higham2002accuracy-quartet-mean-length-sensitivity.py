"""How the quartet distance depends on the mean total quartet length s.

Notation as in endres2003metric-lin1991divergence-quartet-jsd.py.  Tree T gives
quartet q of a fixed sample Q of N quartets the scaled length

    x_q = k c_q / s,   s = (1/N) sum_{q in Q} (c_q + p_q),   c_q, p_q >= 0,

with c_q the central length, p_q the pendant length, and k > 0 a constant of
the framework (endres2003metric-tavare1986-quartet-scale-and-rate.py).  The
distribution is pi(x_q, tau_q).  J_q is the Jensen-Shannon divergence in bits
between the two trees' distributions on q (lin1991divergence Eq. 4.1), and
d^2 = (1/N) sum_q J_q.  J'_q is the partial derivative of J_q in the scaled
length of the first tree.  t_q = c_q + p_q is the total length of the
quartet tree of q.

This script derives:

  1. Scale invariance.  d^2 is homogeneous of degree 0 in all the edge
     lengths of each tree, so sum_q (c_q d/dc_q + p_q d/dp_q) d^2 = 0.
  2. The mean-length term.  At fixed lengths,
         d d^2 / d s = -(1/(N s)) sum_q x_q J'_q.
     The total derivatives in one central length and in one pendant length
     are
         d d^2 / d c_m = (k / (N s)) [J'_m - (1/(N k)) sum_q x_q J'_q],
         d d^2 / d p_m = -(1/(N^2 s)) sum_q x_q J'_q.
     The common term removes from the gradient its component along a common
     rescaling.  A pendant length enters only through s.
  3. The share of the mean-length term in the step of one edge.  A change
     Delta of the length of one edge changes c_q by Delta for the N_S
     quartets of a set S whose central path holds the edge, and p_q by Delta
     for the N_P quartets of a set P whose pendant paths hold it.  The
     mean-length term is then -R times the direct term, with
         R = <x J'>_Q (N_S + N_P) / (k N_S <J'>_S),
     where <.>_Q and <.>_S are means over Q and over S.  A leaf edge has
     N_S = 0 and changes d^2 only through s.  R depends on the trees, and is
     not derived here.
  4. A bound on the sensitivity of J to a relative change of one scaled
     length: |x dJ/dx| <= G(x) = (x/3) e^-x (2 log2 3 + x / ln 2), for any
     distribution of the other tree.  G has one maximum, G_max.  A common
     relative error delta in s changes every x_q by the factor 1 - delta to
     first order, and so changes d^2 by at most |delta| G_max.
  5. The sample's s.  On a sample, d^2 depends on the sample through the s
     of both trees, as well as through the quartets it holds.  To first
     order about the means S1 and S2 of t_q over all quartets, d^2 on Q is
     the sample mean of
         Y_q = J_q(S1, S2) - beta_1 (t1_q / S1 - 1) - beta_2 (t2_q / S2 - 1),
     with beta_i the mean over all quartets of x_iq dJ_q/dx_i, a fixed value
     per quartet.  So the variance of a sample mean drawn without replacement
     applies to Y in place of J
     (estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py
     section 1).  Both the central and the pendant lengths enter Y.
  6. Floating point.  Let x_q be computed with a relative error delta_q.  To
     first order J_q changes by delta_q x_q dJ_q/dx_q, and by section 4 that
     is at most |delta_q| G_max.  Both trees enter, so d^2 changes by at most
     (delta_1 + delta_2) G_max, delta_i the largest |delta_q| of tree i.  The
     parts of delta_q, cited and not checked here: c_q and p_q are sums of at
     most k_e non-negative edge lengths, each with relative error at most
     gamma_(k_e - 1) by recursive summation (higham2002accuracy Eq. 4.4,
     gamma_n = n u / (1 - n u)).  t_q = c_q + p_q adds one rounding.  s sums
     the N values t_q, which adds gamma_(N-1), and the division by N adds u.
     The error of c_q enters x_q once in c_q and once through s, with the
     possibility of opposite signs.  The division of c_q by s and the
     product with k add u each.  So to first order
         |delta_q| <= gamma_(N-1) + 2 gamma_(k_e - 1) + 4u.
  7. Continuity at the star tree.  Let T_t be T with every internal edge
     multiplied by t in [0, 1] and every leaf edge unchanged and positive.
     Then x_q(t) <= k t c_q / s_leaf, with s_leaf > 0 the mean over the
     sample of the leaf-edge part of p_q, so every x_q goes to 0 with t.  The
     divergence of a quartet from the uniform distribution is at most
     B(x) = (2/3) log2 3 x + x^2 / (6 ln 2).  So the squared distance from
     T_t to any tree whose sampled quartets are all unresolved, the star tree
     included, is at most (1/N) sum_q B(k t c_q / s_leaf), which goes to 0
     with t.  The same holds for any sequence of trees whose internal edges
     go to 0 and whose s_leaf stays at or above some sigma > 0: then
     s >= s_leaf >= sigma and c_q goes to 0, so x_q <= k c_q / sigma goes to
     0.  The star tree has s = s_leaf > 0 and needs no special case.
     s = 0 only when every edge of every sampled quartet tree is zero.  Along
     a ray of such lengths x does not change (section 1), so no value at
     s = 0 is continuous.  The uniform distribution is the only one that
     treats the three types alike, so the definition there is x_q = 0.

The mean central length cbar is not the denominator because x = x* c / cbar
does not change when the internal edges shrink together, so a near-star tree
reads as resolved as T, and the star tree is a jump.  The check is in section
7.

Underived, carried as free symbols: k, R and its parts, delta_1 and delta_2,
the unit roundoff u, N, k_e, s_leaf, sigma, and the per-quartet error of J in
floating point, which depends on how J is evaluated and is outside this
script.

Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence; base 2).
Ref: higham2002accuracy (Ch. 4: Eq. 4.4, recursive summation; Ch. 3, gamma_n).
Ref: estabrook1985comparison (quartets and their inherited subtrees, p. 196).
"""
import itertools

import mpmath as mp
import sympy as sp

LN2 = sp.log(2)


def f(v):
    return 1 - sp.Rational(2, 3) * sp.exp(-v)


def dist(v, tau):
    return [f(v) if k == tau else (1 - f(v)) / 2 for k in range(3)]


def h_bits(p):
    return -sum(pk * sp.log(pk) for pk in p) / LN2


def jsd(p, q):
    m = [(a + b) / 2 for a, b in zip(p, q)]
    return h_bits(m) - (h_bits(p) + h_bits(q)) / 2


UNIFORM = [sp.Rational(1, 3)] * 3

# ---------------------------------------------------------------------------
# 1. Scale invariance, and 2. the mean-length term.
#
# Three quartets, each with its own divergence J_q as an unspecified function
# of the first tree's scaled length.  The second tree is held fixed.

Nq = 3
c = sp.symbols(f"c0:{Nq}", positive=True)
pp = sp.symbols(f"p0:{Nq}", positive=True)
kk, t = sp.symbols("k t", positive=True)
Jf = [sp.Function(f"J{q}") for q in range(Nq)]
s_expr = sum(a + b for a, b in zip(c, pp)) / Nq
xq = [kk * ck / s_expr for ck in c]
d2 = sum(Jf[q](xq[q]) for q in range(Nq)) / Nq

euler = sum(c[m] * sp.diff(d2, c[m]) + pp[m] * sp.diff(d2, pp[m]) for m in range(Nq))
assert sp.simplify(euler) == 0
scaled = d2.subs({**{ck: t * ck for ck in c}, **{pk: t * pk for pk in pp}},
                 simultaneous=True)
assert sp.simplify(scaled - d2) == 0
print("1. d^2 is homogeneous of degree 0 in all edge lengths: "
      "sum (c d/dc + p d/dp) d^2 = 0  [OK]")

y = sp.Symbol("y")


def jprime(q, at):
    return sp.Subs(sp.Derivative(Jf[q](y), y), y, at)


sb = sp.Symbol("s", positive=True)
d2_s = sum(Jf[q](kk * c[q] / sb) for q in range(Nq)) / Nq
x_at = [kk * c[q] / sb for q in range(Nq)]
claim_s = -sum(x_at[q] * jprime(q, x_at[q]) for q in range(Nq)) / (Nq * sb)
assert sp.simplify((sp.diff(d2_s, sb) - claim_s).doit()) == 0

common = sum(xq[q] * jprime(q, xq[q]) for q in range(Nq))
for m in range(Nq):
    claim_c = kk / (Nq * s_expr) * (jprime(m, xq[m]) - common / (Nq * kk))
    assert sp.simplify((sp.diff(d2, c[m]) - claim_c).doit()) == 0
    claim_p = -common / (Nq ** 2 * s_expr)
    assert sp.simplify((sp.diff(d2, pp[m]) - claim_p).doit()) == 0
print("2. d d^2/d s = -(1/(N s)) sum x J'; d d^2/d c_m = (k/(N s)) [J'_m - "
      "(1/(N k)) sum x J']; d d^2/d p_m = -(1/(N^2 s)) sum x J'  [OK]")

# ---------------------------------------------------------------------------
# 3. The share of the mean-length term in the step of one edge.
#
# Delta c_q = Delta for q in S, Delta p_q = Delta for q in P, so
# Delta s = Delta (N_S + N_P) / N.  The direct term sums J'_m over S.

Ns, Np, Nall = sp.symbols("N_S N_P N", positive=True)
Jp_S, xJp_Q, Dl, ss = sp.symbols("Jbar_S xJbar_Q Delta s", positive=True)
direct = kk / (Nall * ss) * Dl * Ns * Jp_S
mean_term = -(Nall * xJp_Q) / (Nall * ss) * Dl * (Ns + Np) / Nall
R = sp.simplify(-mean_term / direct)
assert sp.simplify(R - xJp_Q * (Ns + Np) / (kk * Ns * Jp_S)) == 0
print("3. mean-length term = -R x direct term, R = <x J'>_Q (N_S + N_P) / "
      "(k N_S <J'>_S); R is not fixed by the theory  [OK]")

# ---------------------------------------------------------------------------
# 4. A bound on |x dJ/dx|.
#
# (a) With Q fixed, dJ/dP_k = (1/2) log2(P_k / M_k) + const, and the constant
#     cancels because the entries of dP sum to 0.  So
#         dJ/dx = (1/2) sum_k pi'_k log2(pi_k / m_k).

x = sp.Symbol("x", positive=True)
q3 = sp.symbols("q0:3", positive=True)
P = dist(x, 0)
J_gen = jsd(P, list(q3))
dJ = sp.diff(J_gen, x)
M = [(a + b) / 2 for a, b in zip(P, q3)]
claim_dJ = sum(sp.diff(P[k], x) * sp.log(P[k] / M[k]) for k in range(3)) / (2 * LN2)
assert sp.simplify(sp.expand_log(dJ - claim_dJ, force=True)) == 0

# (b) Each log ratio.  pi_k / m_k = 2 pi_k / (pi_k + q_k) lies in
#     [2 pi_k / (pi_k + 1), 2], since 0 <= q_k <= 1, and 2 pi_k / (pi_k + 1)
#     >= pi_k.  So |log2(pi_k / m_k)| <= max(1, -log2 pi_k).  pi_0 = f >= 1/3
#     gives log2 3.  pi_1 = pi_2 = e^-x / 3 gives (x + ln 3) / ln 2 >= log2 3.
#     With |pi'_0| = (2/3) e^-x and |pi'_1| = |pi'_2| = (1/3) e^-x,
#         |dJ/dx| <= (1/3) e^-x (2 log2 3 + x / ln 2).

pk = sp.Symbol("p", positive=True)
assert sp.simplify(2 * pk / (pk + 1) - pk - pk * (1 - pk) / (pk + 1)) == 0
low1 = -sp.log(sp.exp(-x) / 3) / LN2
assert sp.simplify(low1 - (x + sp.log(3)) / LN2) == 0
bound_dJ = (sp.Rational(1, 2)
            * (sp.Rational(2, 3) * sp.exp(-x) * sp.log(3) / LN2
               + 2 * sp.Rational(1, 3) * sp.exp(-x) * (x + sp.log(3)) / LN2))
assert sp.simplify(bound_dJ - sp.exp(-x) / 3 * (2 * sp.log(3) / LN2 + x / LN2)) == 0
G = x * bound_dJ
assert sp.simplify(G - x / 3 * sp.exp(-x) * (2 * sp.log(3) / LN2 + x / LN2)) == 0

# (c) G has one maximum.  G' = (e^-x / 3) times a quadratic in x with negative
#     leading coefficient and positive constant term, which has exactly one
#     positive root.
Gp = sp.diff(G, x)
quad = sp.expand(sp.simplify(Gp * 3 * sp.exp(x)))
poly = sp.Poly(quad, x)
assert poly.degree() == 2
lead, const = poly.LC(), poly.coeff_monomial(1)
assert lead.is_negative and const.is_positive
x_max = max(r for r in sp.solve(quad, x) if r.is_positive)
G_max = sp.simplify(G.subs(x, x_max))
print(f"4. |x dJ/dx| <= G(x) = (x/3) e^-x (2 log2 3 + x/ln 2); one maximum at "
      f"x = {float(x_max):.6f}, G_max = {float(G_max):.6f}  [OK]")

# A transcription check against the exact derivative, for anchors of each type
# and the uniform anchor, on a grid of lengths.
mp.mp.dps = 30
for xv in (0.05, 0.4, 1.0, 1.4, 2.5, 6.0, 15.0):
    for anchor in (dist(sp.Float(0.3), 0), dist(sp.Float(4.0), 1),
                   dist(sp.Float(9.0), 2), UNIFORM):
        exact = abs(float((x * sp.diff(jsd(P, anchor), x)).subs(x, xv).evalf(25)))
        assert exact <= float(G.subs(x, xv).evalf(25)) + 1e-15
print("   the bound holds against the exact derivative for anchors of each type "
      "and the uniform anchor on a grid  [OK]")

# ---------------------------------------------------------------------------
# 5. The sample's s.
#
# d^2 on Q is (1/N) sum_{q in Q} J_q(k c1_q / s1_Q, k c2_q / s2_Q): both
# trees take their s over the same sample.  Let S_i be tree i's mean of t_q
# over all quartets and s_i,Q = S_i + eps Dlt_i, with
# Dlt_i = (1/N) sum_{q in Q} (ti_q - S_i).  The first-order term in eps is
# the sample mean of -beta_1 (t1_q / S1 - 1) - beta_2 (t2_q / S2 - 1), with
# beta_i = (1/N) sum_Q x_iq dJ_q/dx_i.  Replacing each beta_i by its mean
# over all quartets changes a product of two first-order deviations, which is
# second order.

eps = sp.Symbol("epsilon")
S1, S2 = sp.symbols("S1 S2", positive=True)
c1Q = sp.symbols(f"k0:{Nq}", positive=True)
c2Q = sp.symbols(f"l0:{Nq}", positive=True)
t1Q = sp.symbols(f"m0:{Nq}", positive=True)
t2Q = sp.symbols(f"n0:{Nq}", positive=True)
Dlt1 = sum(tq - S1 for tq in t1Q) / Nq
Dlt2 = sum(tq - S2 for tq in t2Q) / Nq
J2 = [sp.Function(f"K{q}") for q in range(Nq)]
d2Q = sum(J2[q](kk * c1Q[q] / (S1 + eps * Dlt1), kk * c2Q[q] / (S2 + eps * Dlt2))
          for q in range(Nq)) / Nq
first = sp.diff(d2Q, eps).subs(eps, 0)
y1, y2 = sp.symbols("y1 y2")
x1S = [kk * c1Q[q] / S1 for q in range(Nq)]
x2S = [kk * c2Q[q] / S2 for q in range(Nq)]


def partial(q, var):
    """dJ_q/dx_i at the population scale, for var = y1 or y2."""
    return sp.Subs(sp.Derivative(J2[q](y1, y2), var), (y1, y2), (x1S[q], x2S[q]))


beta1 = sum(x1S[q] * partial(q, y1) for q in range(Nq)) / Nq
beta2 = sum(x2S[q] * partial(q, y2) for q in range(Nq)) / Nq
claim_first = (-beta1 * sum(t1Q[q] / S1 - 1 for q in range(Nq)) / Nq
               - beta2 * sum(t2Q[q] / S2 - 1 for q in range(Nq)) / Nq)
assert sp.simplify((first - claim_first).doit()) == 0
print("5. to first order, d^2 on a sample is the sample mean of Y_q = "
      "J_q(S1, S2) - beta_1 (t1_q/S1 - 1) - beta_2 (t2_q/S2 - 1), t_q = c_q + p_q, "
      "a fixed value per quartet  [OK]")

# ---------------------------------------------------------------------------
# 6. Floating point.
#
# (a) Checked: the effect of a relative error of the scaled lengths.  If the
#     computed scaled lengths are x1 (1 + d1) and x2 (1 + d2), the first-order
#     change of J is d1 x1 dJ/dx1 + d2 x2 dJ/dx2.  By section 4 and the symmetry
#     of J in its two trees, each term is at most |d_i| G_max.  A mean of terms
#     each bounded by B is bounded by B, so |Delta d^2| <= (delta_1 + delta_2)
#     G_max to first order, delta_i the largest |d_i| over the sample.

d1, d2s = sp.symbols("d1 d2", real=True)
xa_, xb_ = sp.symbols("x_a x_b", positive=True)
Jg = sp.Function("J")
perturbed = Jg(xa_ * (1 + eps * d1), xb_ * (1 + eps * d2s))
lin = sp.diff(perturbed, eps).subs(eps, 0).doit()
claim_lin = (d1 * xa_ * sp.Derivative(Jg(xa_, xb_), xa_)
             + d2s * xb_ * sp.Derivative(Jg(xa_, xb_), xb_))
assert sp.simplify(lin - claim_lin.doit()) == 0
print("6a. first order: Delta J = d1 x1 dJ/dx1 + d2 x2 dJ/dx2, so |Delta d^2| <= "
      "(delta_1 + delta_2) G_max for relative errors delta_i of the scaled "
      "lengths  [OK]")

# (b) Cited from higham2002accuracy and argued: the parts of delta_q.  The
#     computed c_q is c_q (1 + a_q) and the computed p_q is p_q (1 + e_q),
#     with |a_q|, |e_q| <= gamma_(k_e - 1) (Eq. 4.4: recursive summation of
#     non-negative terms has relative error at most gamma_(n-1)).  The sum
#     t_q = c_q + p_q of two non-negative values has relative error at most
#     max(|a_q|, |e_q|) + u.  s is the mean of the computed t_q: a weighted
#     mean b_bar of their errors, at most gamma_(k_e - 1) + u, then
#     gamma_(N-1) for the sum and u for the division by N.  The ratio c_q / s
#     has the factor (1 + a_q) / (1 + b_bar), which is a_q - b_bar to first
#     order, at most 2 gamma_(k_e - 1) + u.  The division and the product
#     with k add u each.

u, n, ke = sp.symbols("u n k_e", positive=True)
a_q, b_bar = sp.symbols("a_q b_bar", real=True)
ratio_factor = (1 + eps * a_q) / (1 + eps * b_bar)
assert sp.simplify(sp.diff(ratio_factor, eps).subs(eps, 0) - (a_q - b_bar)) == 0


def gamma(m):
    return m * u / (1 - m * u)


delta_q = gamma(n - 1) + 2 * gamma(ke - 1) + u + u + u + u
assert sp.simplify(delta_q - (gamma(n - 1) + 2 * gamma(ke - 1) + 4 * u)) == 0
assert sp.simplify(sp.limit(delta_q / u, u, 0) - (n + 2 * ke + 1)) == 0
print("6b. cited (higham2002accuracy Eq. 4.4) and argued: |delta_q| <= "
      "gamma_(N-1) + 2 gamma_(k_e-1) + 4u, about (N + 2 k_e + 1) u to first "
      "order  [OK]")

# ---------------------------------------------------------------------------
# 7. Continuity at the star tree.
#
# (a) Shrinking the internal edges.  Each p_q is the sum of an internal part
#     p_int_q and a leaf part p_leaf_q: the four leaf edges of the quartet.
#     Under T_t, c_q -> t c_q, p_int_q -> t p_int_q, p_leaf_q unchanged.  So
#     s(t) = t (C + P_int) + s_leaf >= s_leaf, with C, P_int and s_leaf the
#     sample means, and x_q(t) = k t c_q / s(t) <= k t c_q / s_leaf -> 0.
Cm, Pint, sleaf, cq_ = sp.symbols("C P_int s_leaf c_q", positive=True)
s_t = t * (Cm + Pint) + sleaf
x_t = kk * t * cq_ / s_t
assert sp.limit(x_t, t, 0) == 0
assert sp.simplify(kk * t * cq_ / sleaf - x_t
                   - kk * t * cq_ * t * (Cm + Pint) / (sleaf * s_t)) == 0
print("7a. x_q(t) = k t c_q / (t (C + P_int) + s_leaf) <= k t c_q / s_leaf, "
      "and goes to 0 with t  [OK]")

# (a') Any sequence.  Let the internal edges go to 0 along any sequence, and
#     let the leaf edges change along it with s_leaf >= sigma > 0.  c_q is a
#     sum of internal edges, so c_q -> 0.  s = C + P_int + s_leaf >= sigma.
#     So 0 <= x_q = k c_q / s <= k c_q / sigma -> 0.  The bound below takes
#     s = sigma + D with D = C + P_int + (s_leaf - sigma) >= 0 free.
sigma_, Dfree = sp.symbols("sigma D", positive=True)
x_gen = kk * cq_ / (sigma_ + Dfree)
assert sp.simplify(kk * cq_ / sigma_ - x_gen
                   - kk * cq_ * Dfree / (sigma_ * (sigma_ + Dfree))) == 0
assert sp.limit(kk * cq_ / sigma_, cq_, 0) == 0
print("7a'. any sequence with internal edges -> 0 and s_leaf >= sigma > 0: "
      "x_q <= k c_q / sigma -> 0  [OK]")

# (b) The divergence from the uniform distribution.  kappa(x) = J(pi(x),
#     uniform) has kappa(0) = 0 and |kappa'(x)| <= (1/3) e^-x (2 log2 3 +
#     x / ln 2) <= (1/3) (2 log2 3 + x / ln 2) by section 4(b), so
#     kappa(x) <= B(x) = (2/3) log2 3 x + x^2 / (6 ln 2).  A tree whose
#     sampled quartets are all unresolved gives the uniform distribution on
#     each, so the squared distance from T_t to it is (1/N) sum_q
#     kappa(x_q(t)) <= (1/N) sum_q B(k t c_q / s_leaf), since B increases.
yv = sp.Symbol("y", positive=True)
kap = jsd(dist(x, 0), UNIFORM)
assert sp.simplify(kap.subs(x, 0)) == 0
B = sp.integrate((2 * sp.log(3) / LN2 + yv / LN2) / 3, (yv, 0, x))
assert sp.simplify(B - (sp.Rational(2, 3) * sp.log(3) / LN2 * x + x ** 2 / (6 * LN2))) == 0
assert sp.diff(B, x).subs(x, 0) > 0 and sp.diff(B, x, 2) > 0
for xv in (0.01, 0.1, 0.5, 1.0, 3.0, 10.0):
    assert float(kap.subs(x, xv).evalf(25)) <= float(B.subs(x, xv).evalf(25))
d2_star = B.subs(x, kk * t * cq_ / sleaf)
assert sp.limit(d2_star, t, 0) == 0
print("7b. kappa(x) <= B(x) = (2/3) log2 3 x + x^2/(6 ln 2); d^2(T_t, star) <= "
      "(1/N) sum B(k t c_q / s_leaf) -> 0 as t -> 0  [OK]")

# (c) The case s = 0.  c_q, p_q >= 0, so s = 0 exactly when every edge of
#     every sampled quartet tree is 0.  Along the ray c = r g, p = r h, x
#     does not depend on r, and two directions give two limits.  So no value
#     at s = 0 is continuous.  The only distribution that every relabeling of
#     the three types leaves unchanged is uniform, which is x = 0.
rr = sp.Symbol("r", positive=True)
g1, h1 = [1, 1, 1], [1, 1, 1]
g2, h2 = [3, 0, 0], [0, 0, 0]


def x_on_ray(g, h):
    cs = [rr * gk for gk in g]
    sv = sum(rr * (gk + hk) for gk, hk in zip(g, h)) / len(g)
    return [sp.simplify(kk * ck / sv) for ck in cs]


ray1, ray2 = x_on_ray(g1, h1), x_on_ray(g2, h2)
assert all(sp.diff(v, rr) == 0 for v in ray1 + ray2)
assert ray1 != ray2
w = sp.symbols("w0:3", nonnegative=True)
eqs = [sp.Eq(sum(w), 1)]
for perm in itertools.permutations(range(3)):
    eqs += [sp.Eq(w[k], w[perm[k]]) for k in range(3)]
assert sp.solve(eqs, w, dict=True) == [{wk: sp.Rational(1, 3) for wk in w}]
assert f(0) == sp.Rational(1, 3)
print("7c. s = 0 iff every sampled edge is 0; x is constant along rays, so no "
      "value at s = 0 is continuous; x = 0 (uniform) is the type-symmetric "
      "definition  [OK]")

# (d) The mean central length as the denominator.  Under T_t, c_q -> t c_q
#     and cbar -> t cbar, so x = x* c / cbar does not change with t > 0: a
#     near-star tree reads as resolved as T, and the star tree (t = 0) is a
#     jump.
cbar_s, xs = sp.symbols("cbar x_star", positive=True)
assert sp.simplify(xs * (t * cq_) / (t * cbar_s) - xs * cq_ / cbar_s) == 0
print("7d. with cbar as the denominator, x does not change as the internal "
      "edges shrink, so the star tree is a jump  [OK]")
