"""The scale of the quartet distance, the Poisson-count form, and a rate term.

The quartet distance gives each quartet the distribution

    pi(x) = (f, (1 - f)/2, (1 - f)/2),   f = 1 - (2/3) exp(-x),

over its three types, with the asserted type first.  The mapping f was first
read with x a count of expected substitutions on the central path
(tavare1986-quartet-resolution.py).  The metric uses instead the tree-scaled
length

    x = k_F c / s_T,   s_T = (1/N) sum_{q in Q} (c_q + p_q),

with c the central length of the quartet, p its pendant length, s_T the mean
total quartet length of tree T over the sample Q, and k_F a constant of the
framework F.  x is a ratio of lengths of one tree times a constant.  This
script derives three things that decide how x is set and how branch length
enters the distance.

  1. The scale constant.  x* is the value of x where a relative change of
     length moves pi the most.  The sensitivity is the Fisher information of
     pi with respect to ln x, which sets the second-order term of the JSD
     (endres2003metric, Eq. 7).  x* is the positive root of
     (x - 2) e^x + 4/3 = 0, which is x* = 2 + W_0(-4 / (3 e^2)) with W_0 the
     principal branch of the Lambert W function.  hifuku.precision computes
     x* in float64 from this equation.  With
         k_F = x* r_F,   r_F = the geometric mean over the anchor trees A of
                               F of s_A / cbar_A,
     where cbar_A is the mean central length of anchor A over its sample, a
     quartet of an anchor whose central length is cbar_A has x = x* r_F /
     (s_A / cbar_A), which is x* when the ratio s_A / cbar_A of that anchor
     equals r_F.  So k_F puts an anchor quartet of typical central length
     near x*.  r_F is computed from the anchor trees of each framework.  It is
     not derived, and the script carries it as a free symbol.  With k_F
     fixed, x does not change when every branch length of T is multiplied by
     one factor.
  2. The Poisson-count form.  Each tree predicts the joint distribution of the
     type and the substitution count K ~ Poisson(x) on the central path
     (tavare1986).  The JSD between two such joints has a closed form when the
     types differ.  When the types agree, it is the JSD between two Poisson
     distributions.  For large x it depends on sqrt(x1) - sqrt(x2), so two
     genes with the same per-site rate and different alignment lengths are
     far apart.
  3. A rate term.  The squared Hellinger distance between two exponential
     distributions with means s1 and s2.  It depends only on s1/s2, it is
     bounded by 1, and it is half a squared L2 distance, so it embeds in
     Hilbert space.  A positive mix of it with the quartet distance on a fixed
     sample is again a Hilbert distance.

Not derived here, and declared as choices: the denominator s_T, the use of
the geometric mean for r_F, and the tree statistic that carries the rate
(also s_T).  r_F and the weight of the rate term are free parameters.  Result
1 places a quartet of typical anchor central length near the point of
greatest sensitivity.  The central lengths of a tree spread about their mean,
so it does not follow that x* maximizes the sensitivity of the whole sample.
How d^2 depends on s_T, and the case s_T = 0, are derived in
lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py.

Ref: endres2003metric (Eq. 7: the second-order term of the JSD).
Ref: tavare1986gtr (Jukes-Cantor exit rate 1; Poisson substitution count).
Ref: fuglede2004jensenshannon (the kernel K; the Hilbert embedding of sqrt(JSD)).
Ref: hellinger1909begrundung (section 4, Eqs. 5a, 5b: the integrals
     int (df)^2 / dg and int df df1 / dg as limits of sums over finer
     partitions; Eq. 6b: their Schwarz inequality; p. 238: for differentiable
     functions they are ordinary integrals of derivative quotients).
"""
import mpmath as mp
import sympy as sp

x, eps = sp.symbols("x epsilon", positive=True)
ln2 = sp.log(2)


def kfun(a, b):
    """K of fuglede2004jensenshannon, in nats."""
    return a / 2 * sp.log(2 * a / (a + b)) + b / 2 * sp.log(2 * b / (a + b))


def h_pos(ps):
    """Shannon entropy in nats of positive entries."""
    return -sum(p * sp.log(p) for p in ps)


def jsd_pos(ps, qs):
    ms = [(p + q) / 2 for p, q in zip(ps, qs)]
    return h_pos(ms) - (h_pos(ps) + h_pos(qs)) / 2


# ---------------------------------------------------------------------------
# 1. The scale constant.
#
# The Fisher information of pi with respect to x is
#     I_x = sum_k (d pi_k / dx)^2 / pi_k,
# and with respect to u = ln x it is I_u = x^2 I_x.  To second order,
#     JSD(pi(x), pi(x e^eps)) = I_u eps^2 / 8  nats.

e = sp.exp(-x)
f = 1 - sp.Rational(2, 3) * e
g = e / 3
pis = [f, g, g]
I_x = sum(sp.diff(p, x) ** 2 / p for p in pis)
I_x_closed = sp.Rational(4, 9) * e ** 2 / f + sp.Rational(2, 3) * e
assert sp.simplify(I_x - I_x_closed) == 0
I_u = x ** 2 * I_x_closed

shifted = [p.subs(x, x * sp.exp(eps)) for p in pis]
series = sp.series(jsd_pos(pis, shifted), eps, 0, 3).removeO()
assert sp.simplify(series - I_u * eps ** 2 / 8) == 0

# I_u is zero at both ends: x^2 * 2 as x -> 0, (2/3) x^2 e^{-x} as x -> oo.
assert sp.limit(I_u, x, 0) == 0
assert sp.limit(I_u, x, sp.oo) == 0
dI = sp.diff(I_u, x)
# dI_u/dx = -6 x h(x) / (3 e^x - 2)^2 with h(x) = (x - 2) e^x + 4/3, so for
# x > 0 its sign is the opposite of the sign of h.  h' = (x - 1) e^x and
# h'' = x e^x > 0, and h(0) = -2/3 < 0 < h(2) = 4/3, so h has one root on
# (0, oo) and it lies in (1, 2).
h = (x - 2) * sp.exp(x) + sp.Rational(4, 3)
assert sp.simplify(dI - (-6 * x * h / (3 * sp.exp(x) - 2) ** 2)) == 0
assert sp.diff(h, x, 2) == x * sp.exp(x)
assert h.subs(x, 0) < 0 < h.subs(x, 2) and h.subs(x, 1) < 0
# The root in closed form: with x = 2 + w, h = e^2 w e^w + 4/3, which is zero
# where w e^w = -4 / (3 e^2).  That argument is above -1/e, and the root in
# (1, 2) has w in (-1, 0), so w = W_0(-4 / (3 e^2)).
w = sp.symbols("w", real=True)
z = -sp.Rational(4, 3) * sp.exp(-2)
assert sp.simplify(h.subs(x, 2 + w) - (sp.exp(2) * w * sp.exp(w) + sp.Rational(4, 3))) == 0
assert sp.simplify(sp.exp(2) * z + sp.Rational(4, 3)) == 0
assert z > -sp.exp(-1)
x_star_closed = 2 + sp.LambertW(z)
x_star = sp.nsolve(dI, x, 1.8, prec=30)
assert abs(sp.N(x_star_closed - x_star, 30)) < sp.Rational(1, 10**25)
# The sign of dI/dx changes once, from + to -, on a grid over (0, 20].
signs = [sp.sign(dI.subs(x, sp.Rational(k, 50)).evalf(40)) for k in range(1, 1001)]
changes = [k for k in range(1, len(signs)) if signs[k] != signs[k - 1]]
assert len(changes) == 1 and signs[0] > 0 and signs[-1] < 0
assert abs(changes[0] / 50 - float(x_star)) < 0.05
print(f"1. I_u = x^2 [(4/9) e^-2x / f + (2/3) e^-x]; JSD = I_u eps^2 / 8 nats "
      f"to second order; I_u has one maximum, at x* = {float(x_star):.6f}, "
      f"where f = {float(f.subs(x, x_star)):.6f}  [OK]")

# The framework constant.  r_F is the geometric mean of the ratios
# rho_A = s_A / cbar_A of the anchors, a free symbol per anchor.  An anchor
# quartet with c = cbar_A has x = k_F cbar_A / s_A = x* r_F / rho_A, which is
# x* when rho_A = r_F.  Each rho_A is a ratio of lengths of one anchor, so
# multiplying every branch length of one anchor by a factor leaves r_F, and
# so k_F, unchanged.
n_anchor = 3
rho_a = sp.symbols(f"rho_A0:{n_anchor}", positive=True)
r_F = sp.prod(rho_a) ** sp.Rational(1, n_anchor)
k_F = x_star * r_F
cbar_A, s_A, t = sp.symbols("cbar_A s_A t", positive=True)
assert sp.simplify((k_F * cbar_A / s_A).subs(s_A, rho_a[0] * cbar_A)
                   - x_star * r_F / rho_a[0]) == 0
R_sym, rho_sym = sp.symbols("R rho", positive=True)
assert sp.simplify((x_star * R_sym / rho_sym).subs(rho_sym, R_sym) - x_star) == 0
# When every anchor has the same ratio R, r_F = R and every anchor quartet
# with c = cbar_A has x = x*.
assert sp.simplify(r_F.subs({rho_a[k]: R_sym for k in range(n_anchor)}) - R_sym) == 0
assert sp.simplify((t * s_A) / (t * cbar_A) - s_A / cbar_A) == 0
print("   k_F = x* r_F puts an anchor quartet with c = cbar_A at x* r_F / "
      "(s_A / cbar_A), which is x* when s_A / cbar_A = r_F; r_F does not change "
      "when one anchor is rescaled  [OK]")

# Tree scaling: x = k_F c / s_T.  Multiplying every branch length of T by t
# multiplies every c_q and p_q by t, so c and s_T, and x does not change
# while k_F is fixed.
cq = sp.symbols("c0:3", positive=True)
pq = sp.symbols("p0:3", positive=True)
sT = sum(a + b for a, b in zip(cq, pq)) / 3
sT_scaled = sum(t * a + t * b for a, b in zip(cq, pq)) / 3
assert sp.simplify(k_F * (t * cq[0]) / sT_scaled - k_F * cq[0] / sT) == 0
print("   x = k_F c / s_T does not change when every branch length of T is "
      "multiplied by one factor, with k_F fixed  [OK]")

# ---------------------------------------------------------------------------
# 2. The Poisson-count form.
#
# Tree i predicts P_i(tau, k).  For k = 0 the type is uniform:
# P_i(tau, 0) = a_i / 3 with a_i = exp(-x_i).  For k >= 1 the type is the
# asserted type tau_i: P_i(tau_i, k) = Poisson(k; x_i).
#
# Different types.  For k >= 1 the supports are disjoint, and an entry p
# against 0 adds p/2 bits.  The three k = 0 entries add K(a1, a2) nats in all.
#     J_diff = 1 - (a1 + a2)/2 + K(a1, a2) / ln 2   bits.
# The same type.  The k = 0 entries split identically in thirds, so the JSD
# is the JSD between Poisson(x1) and Poisson(x2).
# An unresolved quartet asserts no type and puts all its mass at k = 0, which
# is x = 0, a = 1.

a1, a2 = sp.symbols("a1 a2", positive=True)
J_diff = 1 - (a1 + a2) / 2 + kfun(a1, a2) / ln2
k0_entries = 3 * (sp.Rational(1, 2) * (a1 / 3) * sp.log(2 * a1 / (a1 + a2))
                  + sp.Rational(1, 2) * (a2 / 3) * sp.log(2 * a2 / (a1 + a2)))
assert sp.simplify(sp.expand_log(k0_entries - kfun(a1, a2), force=True)) == 0


def poisson_jsd_bits(x1, x2, terms=400):
    """The JSD between Poisson(x1) and Poisson(x2), summed term by term."""
    total = mp.mpf(0)
    for k in range(terms):
        p = mp.e ** (-x1) * x1 ** k / mp.factorial(k)
        q = mp.e ** (-x2) * x2 ** k / mp.factorial(k)
        m = (p + q) / 2
        for v in (p, q):
            if v > 0:
                total += v * mp.log(v / m) / 2
    return total / mp.log(2)


def joint_jsd_bits(x1, t1, x2, t2, terms=400):
    """The JSD between the two joints, summed entry by entry."""
    entries = {}
    for tree, (xi, ti) in enumerate(((x1, t1), (x2, t2))):
        for tau in range(3):
            entries.setdefault((tau, 0), [0, 0])[tree] = mp.e ** (-xi) / 3
        if ti is not None:
            for k in range(1, terms):
                entries.setdefault((ti, k), [0, 0])[tree] = (
                    mp.e ** (-xi) * xi ** k / mp.factorial(k))
    total = mp.mpf(0)
    for p, q in entries.values():
        m = (mp.mpf(p) + q) / 2
        for v in (p, q):
            if v > 0:
                total += v * mp.log(v / m) / 2
    return total / mp.log(2)


mp.mp.dps = 40
for xa, xb in ((mp.mpf(1) / 4, mp.mpf(3)), (mp.mpf(2), mp.mpf(2)),
               (mp.mpf(7), mp.mpf(1) / 10), (mp.mpf(30), mp.mpf(45))):
    closed = J_diff.subs({a1: sp.exp(-sp.Float(str(xa), 40)),
                          a2: sp.exp(-sp.Float(str(xb), 40))}).evalf(35)
    assert abs(joint_jsd_bits(xa, 0, xb, 1) - mp.mpf(str(closed))) < mp.mpf(10) ** -25
    assert abs(joint_jsd_bits(xa, 2, xb, 2) - poisson_jsd_bits(xa, xb)) < mp.mpf(10) ** -25
    # The unresolved quartet: J_diff at a1 = 1 and the Poisson JSD at x1 = 0.
    unres = J_diff.subs({a1: 1, a2: sp.exp(-sp.Float(str(xb), 40))}).evalf(35)
    assert abs(joint_jsd_bits(0, None, xb, 1) - mp.mpf(str(unres))) < mp.mpf(10) ** -25
    assert abs(poisson_jsd_bits(mp.mpf(0), xb) - mp.mpf(str(unres))) < mp.mpf(10) ** -25

assert sp.limit(sp.limit(J_diff.subs({a1: sp.exp(-x), a2: sp.exp(-eps)}), x, sp.oo),
                eps, sp.oo) == 1
print("2. J_diff = 1 - (a1+a2)/2 + K(a1,a2)/ln 2 bits; the same type gives the "
      "Poisson JSD; an unresolved quartet is x = 0 in both; long paths of "
      "different types give 1 bit  [OK]")

# Second order: the Fisher information of Poisson(x) is 1/x, so
#     JSD(Poisson(x), Poisson(x + eps)) = eps^2 / (8 x)  nats
#                                       = (sqrt(x + eps) - sqrt(x))^2 / 2
# to second order.  The scale that separates two counts is sqrt(x).
kk = sp.Symbol("k", integer=True, nonnegative=True)
fisher = sp.summation((kk - x) ** 2 * x ** kk / sp.factorial(kk), (kk, 0, sp.oo)) \
    * sp.exp(-x) / x ** 2
assert sp.simplify(fisher - 1 / x) == 0
sq = sp.series((sp.sqrt(x + eps) - sp.sqrt(x)) ** 2 / 2, eps, 0, 3).removeO()
assert sp.simplify(sq - eps ** 2 / (8 * x)) == 0
# A numerical check of the second-order term at x = 100.
small = poisson_jsd_bits(mp.mpf(100), mp.mpf(100) + mp.mpf(1) / 100) * mp.log(2)
assert abs(small / (mp.mpf(1) / 10 ** 4 / 800) - 1) < mp.mpf(10) ** -2
# The delta method: Var(sqrt(K)) -> (d sqrt(x)/dx)^2 x = 1/4 for every x.
assert sp.simplify(sp.diff(sp.sqrt(x), x) ** 2 * x) == sp.Rational(1, 4)

# Two genes with the same per-site central length cs and alignment lengths L1
# and L2 have counts x_i = cs L_i.  Their separation sqrt(x1) - sqrt(x2) is
# sqrt(cs) (sqrt(L1) - sqrt(L2)), which grows without bound with cs when
# L1 != L2.  The Poisson-count form therefore separates genes by alignment
# length alone.
cs, L1, L2 = sp.symbols("c_s L1 L2", positive=True)
assert sp.simplify(sp.sqrt(cs * L1) - sp.sqrt(cs * L2)
                   - sp.sqrt(cs) * (sp.sqrt(L1) - sp.sqrt(L2))) == 0
print("   Fisher information of Poisson(x) is 1/x; JSD = (sqrt x1 - sqrt x2)^2 "
      "/ 2 nats to second order; equal per-site lengths and unequal alignment "
      "lengths separate as sqrt(c_s) (sqrt L1 - sqrt L2)  [OK]")

# ---------------------------------------------------------------------------
# 3. The rate term.
#
# hellinger1909begrundung section 4 defines int df df1 / dg as the limit of
# sum (Delta f)(Delta f1) / (Delta g).  Take dg = dy and df_i = sqrt(p_i) dy
# for densities p_i.  By the remark on p. 238 the integrals become ordinary
# integrals: Eq. 5a gives int (df_i)^2 / dg = int p_i dy = 1, and Eq. 5b gives
# the affinity A = int sqrt(p1 p2) dy.  The squared Hellinger distance is
#     H^2 = (1/2) int (sqrt(p1) - sqrt(p2))^2 dy = (1/2)(1 + 1) - A = 1 - A,
# and Eq. 6b, A^2 <= 1 * 1, gives 0 <= H^2.
#
# For exponential densities p_i(y) = exp(-y/s_i)/s_i on y >= 0,
#     H^2 = 1 - 2 sqrt(s1 s2)/(s1 + s2).
# With r = s1/s2 this is 1 - sech(ln(r)/2), a function of r alone.

s1, s2, y, r = sp.symbols("s1 s2 y r", positive=True)
p1 = sp.exp(-y / s1) / s1
p2 = sp.exp(-y / s2) / s2
for p_i in (p1, p2):
    assert sp.simplify(sp.integrate(p_i, (y, 0, sp.oo))) == 1
affinity = sp.integrate(sp.sqrt(p1 * p2), (y, 0, sp.oo), conds="none")
assert sp.simplify(affinity - 2 * sp.sqrt(s1 * s2) / (s1 + s2)) == 0
# Eq. 6b for this pair: A <= 1, which is the AM-GM inequality.
assert sp.simplify((s1 + s2) ** 2 - 4 * s1 * s2 - (s1 - s2) ** 2) == 0
H2 = sp.integrate((sp.sqrt(p1) - sp.sqrt(p2)) ** 2, (y, 0, sp.oo), conds="none") / 2
H2_closed = 1 - 2 * sp.sqrt(s1 * s2) / (s1 + s2)
assert sp.simplify(H2 - H2_closed) == 0
H2_r = sp.simplify(H2_closed.subs(s1, r * s2))
assert sp.simplify(H2_r - (1 - 1 / sp.cosh(sp.log(r) / 2)).rewrite(sp.exp)) == 0
assert sp.simplify(H2_closed.subs({s1: t * s1, s2: t * s2}) - H2_closed) == 0
assert sp.limit(H2_r, r, sp.oo) == 1
assert H2_r.subs(r, 1) == 0
lr = sp.Symbol("ell", real=True)
assert sp.series(1 - 1 / sp.cosh(lr / 2), lr, 0, 3).removeO() == lr ** 2 / 8
print("3. H^2(Exp(s1), Exp(s2)) = 1 - 2 sqrt(s1 s2)/(s1 + s2) = 1 - sech(ln r / 2): "
      "depends on r = s1/s2 only, 0 at r = 1, 1 as r -> oo, (ln r)^2 / 8 for r "
      "near 1  [OK]")

# H^2 is half the squared L2 distance between sqrt(p1) and sqrt(p2), so
# y -> sqrt(p(y)/2) is an isometric embedding of sqrt(H^2) in L2.
#
# The mixed distance.  With the quartet embedding phi_Q of
# endres2003metric-lin1991divergence-quartet-jsd.py section 6 and the
# embedding phi_R above, the map
#     tree -> (sqrt(1 - rho) phi_Q, sqrt(rho) phi_R)
# into the direct sum has squared distances (1 - rho) d_Q^2 + rho H^2.  The
# check below is that identity for the squared norm of a direct sum.
rho = sp.Symbol("rho", nonnegative=True)
u1, u2, v1, v2 = sp.symbols("u1 u2 v1 v2", real=True)
lhs = (sp.sqrt(1 - rho) * u1 - sp.sqrt(1 - rho) * u2) ** 2 \
    + (sp.sqrt(rho) * v1 - sp.sqrt(rho) * v2) ** 2
assert sp.expand(lhs - ((1 - rho) * (u1 - u2) ** 2 + rho * (v1 - v2) ** 2)) == 0
print("   sqrt(H^2) is an L2 distance; (1 - rho) d_Q^2 + rho H^2 is a squared "
      "distance in the direct sum of the two embeddings  [OK]")
