"""How the quartet distance depends on the mean central length cbar.

Notation as in endres2003metric-lin1991divergence-quartet-jsd.py.  Tree T gives
quartet q of a fixed sample Q of N quartets the scaled length

    x_q = x* c_q / cbar,   cbar = (1/N) sum_{q in Q} c_q,   c_q >= 0,

and the distribution pi(x_q, tau_q).  J_q is the Jensen-Shannon divergence in
bits between the two trees' distributions on q (lin1991divergence Eq. 4.1),
and d^2 = (1/N) sum_q J_q.  J'_q is the partial derivative of J_q in the
scaled length of the first tree.

This script derives:

  1. Scale invariance.  d^2 is homogeneous of degree 0 in the central lengths
     of each tree, so sum_k c_k (d d^2 / d c_k) = 0.
  2. The mean-length term.  At fixed central lengths,
         d d^2 / d cbar = -(1/(N cbar)) sum_q x_q J'_q,
     and the total derivative in one central length is
         d d^2 / d c_k = (x* / (N cbar)) [J'_k - (1/(N x*)) sum_q x_q J'_q].
     The second term is the mean-length term.  It removes from the gradient
     its component along a common rescaling.
  3. The share of the mean-length term in the step of one edge.  A change
     Delta of an internal edge length changes c_q by Delta for the quartets of
     a set S whose central path holds the edge.  The mean-length term is then
     -R times the direct term, with
         R = <x J'>_Q / (x* <J'>_S),
     where <.>_Q and <.>_S are means over Q and over S.  R depends on the
     trees, and is not derived here.
  4. A bound on the sensitivity of J to a relative change of one scaled
     length: |x dJ/dx| <= G(x) = (x/3) e^-x (2 log2 3 + x / ln 2), for any
     distribution of the other tree.  G has one maximum, G_max.  A common
     relative error delta in cbar changes every x_q by the factor 1 - delta to
     first order, and so changes d^2 by at most |delta| G_max.
  5. The sample's cbar.  On a sample, d^2 depends on the sample through the
     cbar of both trees, as well as through the quartets it holds.  To first
     order about the means C1 and C2 over all quartets, d^2 on Q is the sample
     mean of
         Y_q = J_q(C1, C2) - beta_1 (c1_q / C1 - 1) - beta_2 (c2_q / C2 - 1),
     with beta_i the mean over all quartets of x_iq dJ_q/dx_i, a fixed value
     per quartet.  So the variance of a sample mean drawn without replacement
     applies to Y in place of J
     (estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py
     section 1).
  6. Floating point.  Let x_q be computed with a relative error delta_q, so
     the computed value is x_q (1 + delta_q).  To first order J_q changes by
     delta_q x_q dJ_q/dx_q, and by section 4 that is at most |delta_q| G_max.
     A mean of such changes is bounded by the largest of them, and both trees
     enter, so d^2 changes by at most (delta_1 + delta_2) G_max, delta_i the
     largest |delta_q| of tree i.  The parts of delta_q, cited and not
     checked here: all c_q are non-negative, so a float32 sum of them has
     relative error at most gamma_(N-1) by recursive summation and at most
     gamma_(ceil(log2 N)) by pairwise summation (higham2002accuracy Eqs. 4.4
     and 4.6, gamma_n = n u / (1 - n u)); the division by N, the division of
     c_q by cbar and the product with x* each add one rounding of relative
     size at most u; each c_q is itself a sum of the k edges on its central
     path, with relative error at most gamma_(k-1).  That error enters the
     ratio c_q / cbar twice: once in c_q, and once through the c_q that make
     up cbar, which can err in the other direction.  So to first order
     |delta_q| <= gamma_(N-1) + 2 gamma_(k-1) + 3u for recursive summation.
  7. The case cbar = 0.  cbar = 0 exactly when every sampled central length is
     zero.  Over all quartets, that is the star tree: every internal edge is
     the central edge of at least one quartet.  The map c -> x has no
     continuous extension to c = 0: along the ray c = t g, x does not depend
     on t, and different directions g give different limits.  The only
     distribution that treats the three types alike is the uniform one, so
     the definition at cbar = 0 is x_q = 0 for every q.  That definition is a
     discontinuity in every direction: a tree whose sampled central lengths
     shrink together keeps a fixed squared distance d^2 from the star tree,
     which lies in (0, kappa] (so d lies in (0, sqrt(kappa)]), until they
     reach zero, and then the distance is 0.

The uniform distribution at cbar = 0 is not the limit when all central lengths
shrink together, and no definition at cbar = 0 is continuous.  The
discontinuity is the price of scale invariance (section 1), not of the choice
of the uniform distribution.

Underived, carried as free symbols: R and its parts, delta_1 and delta_2, the
unit roundoff u, N, and the per-quartet error of J in floating point, which
depends on how J is evaluated and is outside this script.

Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence; base 2).
Ref: higham2002accuracy (Ch. 4: Eq. 4.4, recursive summation; Eq. 4.6,
     pairwise summation; Ch. 3, gamma_n).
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
xs, t = sp.symbols("x_star t", positive=True)
Jf = [sp.Function(f"J{q}") for q in range(Nq)]
cbar = sum(c) / Nq
xq = [xs * ck / cbar for ck in c]
d2 = sum(Jf[q](xq[q]) for q in range(Nq)) / Nq

euler = sum(c[k] * sp.diff(d2, c[k]) for k in range(Nq))
assert sp.simplify(euler) == 0
scaled = d2.subs({ck: t * ck for ck in c}, simultaneous=True)
assert sp.simplify(scaled - d2) == 0
print("1. d^2 is homogeneous of degree 0 in the central lengths: "
      "sum_k c_k d d^2/d c_k = 0  [OK]")

cb = sp.Symbol("cbar", positive=True)
d2_cb = sum(Jf[q](xs * c[q] / cb) for q in range(Nq)) / Nq
x_at = [xs * c[q] / cb for q in range(Nq)]
Jp = [sp.Subs(sp.Derivative(Jf[q](sp.Symbol("y")), sp.Symbol("y")),
              sp.Symbol("y"), x_at[q]) for q in range(Nq)]
dd_cbar = sp.diff(d2_cb, cb)
claim_cbar = -sum(x_at[q] * Jp[q] for q in range(Nq)) / (Nq * cb)
assert sp.simplify((dd_cbar - claim_cbar).doit()) == 0

for k in range(Nq):
    total = sp.diff(d2, c[k])
    xk = [xs * c[q] / cbar for q in range(Nq)]
    Jpk = [sp.Subs(sp.Derivative(Jf[q](sp.Symbol("y")), sp.Symbol("y")),
                   sp.Symbol("y"), xk[q]) for q in range(Nq)]
    claim = xs / (Nq * cbar) * (Jpk[k] - sum(xk[q] * Jpk[q] for q in range(Nq))
                                / (Nq * xs))
    assert sp.simplify((total - claim).doit()) == 0
print("2. d d^2/d cbar = -(1/(N cbar)) sum x_q J'_q; d d^2/d c_k = "
      "(x*/(N cbar)) [J'_k - (1/(N x*)) sum x_q J'_q]  [OK]")

# ---------------------------------------------------------------------------
# 3. The share of the mean-length term in the step of one edge.
#
# Delta c_q = Delta for q in S, 0 otherwise.  The direct term sums J'_k over S;
# the mean-length term is |S| times the common term.

Ns, Nall = sp.symbols("N_S N", positive=True)
Jp_S, xJp_Q, Dl, cbs = sp.symbols("Jbar_S xJbar_Q Delta cbar", positive=True)
direct = xs / (Nall * cbs) * Dl * Ns * Jp_S                 # sum_S J' = N_S <J'>_S
common = -xs / (Nall * cbs) * Dl * Ns * (Nall * xJp_Q) / (Nall * xs)
R = sp.simplify(-common / direct)
assert sp.simplify(R - xJp_Q / (xs * Jp_S)) == 0
print("3. mean-length term = -R x direct term, R = <x J'>_Q / (x* <J'>_S); "
      "R is not fixed by the theory  [OK]")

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
# 5. The sample's cbar.
#
# d^2 on Q is (1/N) sum_{q in Q} J_q(x* c1_q / cbar1_Q, x* c2_q / cbar2_Q):
# both trees take their cbar over the same sample.  Let C_i be tree i's mean
# central length over all quartets and cbar_i,Q = C_i + eps Dlt_i, with
# Dlt_i = (1/N) sum_{q in Q} (ci_q - C_i).  The first-order term in eps is the
# sample mean of -beta_1 (c1_q / C1 - 1) - beta_2 (c2_q / C2 - 1), with
# beta_i = (1/N) sum_Q x_iq dJ_q/dx_i.  Replacing each beta_i by its mean over
# all quartets changes a product of two first-order deviations, which is
# second order.

eps = sp.Symbol("epsilon")
C1, C2 = sp.symbols("C1 C2", positive=True)
c1Q = sp.symbols(f"k0:{Nq}", positive=True)
c2Q = sp.symbols(f"l0:{Nq}", positive=True)
Dlt1 = sum(ck - C1 for ck in c1Q) / Nq
Dlt2 = sum(ck - C2 for ck in c2Q) / Nq
J2 = [sp.Function(f"K{q}") for q in range(Nq)]
d2Q = sum(J2[q](xs * c1Q[q] / (C1 + eps * Dlt1), xs * c2Q[q] / (C2 + eps * Dlt2))
          for q in range(Nq)) / Nq
first = sp.diff(d2Q, eps).subs(eps, 0)
y1, y2 = sp.symbols("y1 y2")
x1C = [xs * c1Q[q] / C1 for q in range(Nq)]
x2C = [xs * c2Q[q] / C2 for q in range(Nq)]


def partial(q, var):
    """dJ_q/dx_i at the population scale, for var = y1 or y2."""
    return sp.Subs(sp.Derivative(J2[q](y1, y2), var), (y1, y2), (x1C[q], x2C[q]))


beta1 = sum(x1C[q] * partial(q, y1) for q in range(Nq)) / Nq
beta2 = sum(x2C[q] * partial(q, y2) for q in range(Nq)) / Nq
claim_first = (-beta1 * sum(c1Q[q] / C1 - 1 for q in range(Nq)) / Nq
               - beta2 * sum(c2Q[q] / C2 - 1 for q in range(Nq)) / Nq)
assert sp.simplify((first - claim_first).doit()) == 0
print("5. to first order, d^2 on a sample is the sample mean of Y_q = "
      "J_q(C1, C2) - beta_1 (c1_q/C1 - 1) - beta_2 (c2_q/C2 - 1), a fixed "
      "value per quartet  [OK]")

# ---------------------------------------------------------------------------
# 6. Floating point.
#
# (a) Checked: the effect of a relative error of the scaled lengths.  If the
#     computed scaled lengths are x1 (1 + d1) and x2 (1 + d2), the first-order
#     change of J is d1 x1 dJ/dx1 + d2 x2 dJ/dx2.  By section 4 and the symmetry
#     of J in its two trees, each term is at most |d_i| G_max.  A mean of terms
#     each bounded by B is bounded by B, so |Delta d^2| <= (delta_1 + delta_2)
#     G_max to first order, delta_i the largest |d_i| over the sample.  A
#     relative error e of cbar alone gives 1 + d = 1/(1 + e), d = -e to first
#     order.

d1, d2s = sp.symbols("d1 d2", real=True)
xa_, xb_ = sp.symbols("x_a x_b", positive=True)
Jg = sp.Function("J")
perturbed = Jg(xa_ * (1 + eps * d1), xb_ * (1 + eps * d2s))
lin = sp.diff(perturbed, eps).subs(eps, 0).doit()
claim_lin = (d1 * xa_ * sp.Derivative(Jg(xa_, xb_), xa_)
             + d2s * xb_ * sp.Derivative(Jg(xa_, xb_), xb_))
assert sp.simplify(lin - claim_lin.doit()) == 0
ee = sp.Symbol("e", positive=True)
assert sp.series(1 / (1 + ee), ee, 0, 2).removeO() == 1 - ee
# The bound then follows by the triangle inequality:
# |d1 x1 J_1 + d2 x2 J_2| <= |d1| |x1 J_1| + |d2| |x2 J_2| <= (|d1| + |d2|) G_max.
print("6a. first order: Delta J = d1 x1 dJ/dx1 + d2 x2 dJ/dx2, so |Delta d^2| <= "
      "(delta_1 + delta_2) G_max for relative errors delta_i of the scaled "
      "lengths  [OK]")

# (b) Cited from higham2002accuracy and argued, not checked: the parts of
#     delta_i.  Eq. 4.4: recursive summation has |E_n| <= (n - 1) u sum |x_i|
#     + O(u^2), and the exact form uses gamma_(n-1).  Eq. 4.6: pairwise
#     summation has |E_n| <= gamma_(ceil(log2 n)) sum |x_i|.  For c_q >= 0,
#     sum |c_q| = sum c_q, so these are relative errors of the sum itself.
#     Each c_q is a sum of the k edges on its central path, relative error at
#     most gamma_(k-1): the computed value is c_q (1 + a_q) with
#     |a_q| <= gamma_(k-1).  The computed cbar is then the mean of the
#     c_q (1 + a_q), so it carries a relative error a_bar that is a weighted
#     mean of the a_q, also at most gamma_(k-1), but not equal to a_q.  The
#     ratio c_q / cbar has the factor (1 + a_q) / (1 + a_bar), which is
#     a_q - a_bar to first order, at most 2 gamma_(k-1).  The division by N,
#     the division of c_q by cbar and the product with x* add one rounding
#     each, at most u.  To first order,
#     |delta_q| <= gamma_(N-1) + 2 gamma_(k-1) + 3u with recursive summation
#     of cbar.  The script checks the first-order form of the ratio and
#     records the first-order sum of these parts.

u, n, k_ = sp.symbols("u n k", positive=True)
a_q, a_bar = sp.symbols("a_q a_bar", real=True)
ratio_factor = (1 + eps * a_q) / (1 + eps * a_bar)
assert sp.simplify(sp.diff(ratio_factor, eps).subs(eps, 0) - (a_q - a_bar)) == 0


def gamma(kk):
    return kk * u / (1 - kk * u)


delta_q = gamma(n - 1) + 2 * gamma(k_ - 1) + 3 * u
assert sp.simplify(sp.limit(delta_q / u, u, 0) - (n + 2 * k_)) == 0
print("6b. cited (higham2002accuracy Eqs. 4.4, 4.6) and argued: "
      "|delta_q| <= gamma_(N-1) + 2 gamma_(k-1) + 3u, about (N + 2k) u to "
      "first order  [OK]")

# ---------------------------------------------------------------------------
# 7. The case cbar = 0.
#
# (a) c_q >= 0, so cbar = 0 exactly when every c_q in the sample is 0.
#
# (b) An internal edge splits the taxa into A and B with |A|, |B| >= 2.  The
#     quartets whose central path holds it take two taxa from each side, and
#     there are C(|A|, 2) C(|B|, 2) >= 1 of them.  Over all quartets, cbar = 0
#     exactly when every internal edge has length 0: the star tree.
a, b = sp.symbols("a b", integer=True, positive=True)
count = sp.binomial(a, 2) * sp.binomial(b, 2)
assert all(count.subs({a: av, b: bv}) >= 1 for av in range(2, 9) for bv in range(2, 9))
assert count.subs({a: 2, b: 2}) == 1
print("7a/b. cbar = 0 iff every sampled central length is 0; every internal "
      "edge is central for C(|A|,2) C(|B|,2) >= 1 quartets, so over all "
      "quartets cbar = 0 is the star tree  [OK]")

# (c) No continuous extension.  Along the ray c = t g, x_q = x* g_q / gbar for
#     every t > 0.  Two directions give two limits as t -> 0.
g1 = [sp.Integer(1), sp.Integer(1), sp.Integer(1)]
g2 = [sp.Integer(3), sp.Integer(0), sp.Integer(0)]
tt = sp.Symbol("t", positive=True)


def x_on_ray(g):
    cs = [tt * gk for gk in g]
    cb_ = sum(cs) / len(cs)
    return [sp.simplify(xs * ck / cb_) for ck in cs]


lim1 = [sp.limit(v, tt, 0) for v in x_on_ray(g1)]
lim2 = [sp.limit(v, tt, 0) for v in x_on_ray(g2)]
assert all(sp.diff(v, tt) == 0 for v in x_on_ray(g1) + x_on_ray(g2))
assert lim1 == [xs, xs, xs] and lim2 == [3 * xs, 0, 0]
assert lim1 != lim2
# Neither limit is the uniform definition x = 0, since the mean of x is x*.
assert any(v != 0 for v in lim1) and any(v != 0 for v in lim2)
print("7c. along c = t g, x does not depend on t; g = (1,1,1) gives "
      "(x*, x*, x*) and g = (3,0,0) gives (3x*, 0, 0) as t -> 0: no continuous "
      "extension to c = 0  [OK]")

# (d) The definition.  The star tree is unchanged by any relabeling of its
#     taxa, and a relabeling permutes the three types of a quartet through all
#     of S3 (quality-baseline script, section 1).  A distribution on three
#     types that every permutation leaves unchanged is uniform.
w = sp.symbols("w0:3", nonnegative=True)
eqs = [sp.Eq(sum(w), 1)]
for perm in itertools.permutations(range(3)):
    eqs += [sp.Eq(w[k], w[perm[k]]) for k in range(3)]
sol = sp.solve(eqs, w, dict=True)
assert sol == [{w[0]: sp.Rational(1, 3), w[1]: sp.Rational(1, 3),
                w[2]: sp.Rational(1, 3)}]
assert f(0) == sp.Rational(1, 3)
print("7d. the only type-symmetric distribution is uniform, which is x = 0: "
      "define x_q = 0 for every q when cbar = 0  [OK]")

# (e) The size of the discontinuity.  On the ray, the distance from the star
#     tree is (1/N) sum_q kappa(x_q) with kappa(x) = J(pi(x), uniform) =
#     B(x, 0) of the quality-baseline script, which is non-decreasing with
#     limit kappa = (1/2) log2 3 - 1/3.  The mean of x_q is x* > 0, so some
#     x_q > 0, and kappa(x) > 0 for x > 0 (J = 0 only for equal
#     distributions, and pi(x) is uniform only at x = 0).  So the squared
#     distance d^2 is in (0, kappa], and d in (0, sqrt(kappa)], for every
#     t > 0, and both are 0 at t = 0.
kap = jsd(dist(x, 0), UNIFORM)
assert sp.simplify(kap.subs(x, 0)) == 0
kappa_lim = sp.limit(kap, x, sp.oo)
assert sp.simplify(kappa_lim - (sp.log(3) / (2 * LN2) - sp.Rational(1, 3))) == 0
assert all(sp.simplify(dist(sp.Float(v), 0)[0] - sp.Rational(1, 3)) != 0
           for v in (0.01, 1.0, 10.0))
X_STAR = sp.Float("1.7737363239205020", 30)
for lim in (lim1, lim2):
    on_ray = [kap.subs(x, v.subs(xs, X_STAR)) for v in lim]
    assert 0 < float(sum(on_ray) / 3) <= float(kappa_lim)
print(f"7e. squared distance d^2 to the star along a ray stays in (0, kappa], "
      f"kappa = {float(kappa_lim):.6f} (d in (0, sqrt(kappa)]), and jumps to 0 "
      "at c = 0  [OK]")
