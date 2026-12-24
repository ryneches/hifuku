"""The chart step of one NNI: its direction, its curvature in the edge length,
and an estimator from the changed quartets.

Notation as in endres2003metric-lin1991divergence-quartet-jsd.py.  A quartet
of the tree has type tau and expected substitution count x on its central
path, and the distribution pi(x, tau): f(x) on tau and (1 - f(x))/2 on each
other type, f(x) = 1 - (2/3) exp(-x).  An anchor gives the quartet the
distribution pi(x_A, alpha), or the uniform distribution when it does not
resolve it.  delta = J(T', A) - J(T, A) is the change of one quartet's JSD
under the move T -> T'.

An NNI across the edge u, with u of count x_u, separates four subtrees: A stays
below u, B moves out, C (the sibling of u) moves in, E is the rest.  A quartet
has n_A, n_B, n_C, n_E leaves in them.

This script derives:

  1. Type flips are antisymmetric in the anchor.  A quartet that flips from
     type 0 to type 1 at fixed x has delta = +g(x, x_A) when the anchor shows
     type 0, -g(x, x_A) when it shows type 1, and 0 when it shows type 2 or
     does not resolve the quartet.  The flipped quartets move the squared
     distance to an anchor by g times the difference of the counts of the two
     anchor states, so the direction of the step is set by the anchors.  The
     antisymmetry is proved; that g > 0 is checked on a grid, not proved.
  2. The curvature of g in x.  g(0, x_A) = 0, and g has a finite positive slope
     at 0 and a finite limit as x grows (checked at one x_A).  On a grid,
     g(x, x_A)/x falls with x, so a step proportional to x overstates the
     flips on long edges.  These are grid checks, not proofs.
  3. Length changes.  A quartet that keeps its type and changes x has delta
     with the sign of d J/d x.  This derivative is positive at every x > 0 when
     the anchor shows another type or does not resolve the quartet.  When the
     anchor shows the same type, it has the sign of x - x_A.  Both are proved
     from the closed form of d J/d x.
  4. The changed set.  A quartet changes type or central length if and only if
     [n_A + n_B = 2] differs from [n_A + n_C = 2], or (n_A, n_B, n_C, n_E) =
     (1, 1, 1, 1).  Its size is the S of the sample-scaling derivation.
  5. An estimator from the changed set.  With n quartets drawn uniformly from
     the S changed quartets, (S/Q) times their mean delta estimates the step
     on all Q quartets without bias.  At equal variance it needs n = N phi c^2
     / (c^2 + 1 - phi) quartets in place of a uniform sample of N, with phi =
     S/Q and c^2 = v/mu^2 the squared coefficient of variation of delta over
     the changed set.  So n <= N phi.
  6. The chart displacement is the linear map of the anchor triangle applied
     to the three steps (fact 1 of estabrook1985comparison-quartet-chart-
     placement.py), so the estimator gives the direction as well as the size.

The estimator holds the denominator s of the tree-scaled length, the mean
total quartet length, fixed.  An NNI changes s, and this changes every
quartet; the estimator
leaves that part out.  The left-out term is -R times the direct term, with R
given in lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py
section 3, and R depends on the trees.  x, x_A, x_u, phi, c^2, v, mu, n and N
are free symbols.

Ref: endres2003metric (the quartet JSD and its metric).
Ref: lin1991divergence (Jensen-Shannon divergence, Eq. 4.1).
Ref: estabrook1985comparison (quartet types and classes, p. 197).
Ref: horvitz1952generalization (variance of a mean under simple random
     sampling without replacement, p. 671).
"""
import itertools
from math import comb as icomb

import sympy as sp

x, xa, xu = sp.symbols("x x_A x_u", positive=True)
LN2 = sp.log(2)


def f(v):
    return 1 - sp.Rational(2, 3) * sp.exp(-v)


def dist(v, tau):
    return [f(v) if k == tau else (1 - f(v)) / 2 for k in range(3)]


UNIFORM = [sp.Rational(1, 3)] * 3


def h_pos(p):
    return -sum(pk * sp.log(pk) for pk in p) / LN2


def jsd(p, q):
    m = [(a + b) / 2 for a, b in zip(p, q)]
    return h_pos(m) - (h_pos(p) + h_pos(q)) / 2


def num(expr, subs):
    return float(expr.subs(subs).evalf(30))


# ---------------------------------------------------------------------------
# 1. Type flips are antisymmetric in the anchor.
#
# The flip takes the tree's distribution from pi(x, 0) to pi(x, 1).  The swap
# of components 0 and 1 maps pi(x, 0) to pi(x, 1), fixes pi(x_A, 2) and the
# uniform distribution, and exchanges pi(x_A, 0) and pi(x_A, 1).  JSD is
# invariant under a common permutation of components.

def swap01(p):
    return [p[1], p[0], p[2]]


for v, tau in ((x, 0), (x, 1), (xa, 0), (xa, 1), (xa, 2)):
    assert all(sp.simplify(a - b) == 0 for a, b in zip(swap01(dist(v, tau)), dist(v, {0: 1, 1: 0, 2: 2}[tau])))
assert swap01(UNIFORM) == UNIFORM


def flip_delta(anchor):
    return jsd(dist(x, 1), anchor) - jsd(dist(x, 0), anchor)


g = flip_delta(dist(xa, 0))
assert sp.simplify(flip_delta(dist(xa, 2))) == 0
assert sp.simplify(flip_delta(UNIFORM)) == 0
assert sp.simplify(flip_delta(dist(xa, 1)) + g) == 0
for xv, xav in itertools.product((0.05, 0.5, 2.0, 6.0), (0.05, 0.5, 2.0, 6.0)):
    assert num(g, {x: xv, xa: xav}) > 0
print("1. flip: delta = +g (anchor old type), -g (anchor new type), "
      "0 (third type or unresolved); g > 0 on a grid  [OK]")

# ---------------------------------------------------------------------------
# 2. The curvature of g in x.

g0 = sp.simplify(g.subs(x, 0))
assert g0 == 0
slope0 = sp.simplify(sp.diff(g, x).subs(x, 0))
# The slope at 0 is (2/3)(1/2) times the difference of the log-ratio terms;
# check it is finite and positive on a grid of x_A.
for xav in (0.05, 0.5, 2.0, 6.0):
    s = num(slope0, {xa: xav})
    assert 0 < s < float("inf")
g_inf = sp.limit(g.subs(xa, 2), x, sp.oo)
assert g_inf.is_finite and float(g_inf) > 0
ratio = g / x
for xav in (0.2, 1.0, 3.0):
    vals = [num(ratio, {x: xv, xa: xav}) for xv in (0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
print(f"2. g(0) = 0, finite positive slope at 0, finite limit (x_A = 2: "
      f"{float(g_inf):.4f}), g/x falls with x on a grid  [OK]")

# ---------------------------------------------------------------------------
# 3. Length changes.
#
# With the anchor Q fixed, dJ/dP_k = (1/2) log2(P_k / M_k) plus a constant that
# cancels because the entries of dP sum to 0.  With pi' = (e^-x / 3)(2, -1, -1)
# and log(P_k / M_k) = ln 2 - ln(1 + Q_k / P_k),
#     dJ/dx = (e^-x / (6 ln 2)) [ln(1 + Q_1/g) + ln(1 + Q_2/g) - 2 ln(1 + Q_0/F)],
# with F = f(x) and g = (1 - F)/2 the tree's entries, and F > g for x > 0.
#
#   Anchor of type 1 (F_A on 1, g_A on 0 and 2):
#     [ln(1 + g_A/g) - ln(1 + g_A/F)] + [ln(1 + F_A/g) - ln(1 + g_A/F)].
#     Both brackets are positive: g < F, and F_A >= g_A.  Type 2 is the same
#     with entries 1 and 2 exchanged.  The uniform anchor is F_A = g_A = 1/3.
#   Anchor of type 0 (F_A on 0):
#     2 [ln(1 + g_A/g) - ln(1 + F_A/F)], positive exactly when g_A/g > F_A/F,
#     that is when F/g > F_A/g_A.  F/g is strictly increasing in x, so this
#     holds exactly when x > x_A.

Fs, gs, FA, gA = sp.symbols("F g F_A g_A", positive=True)
P0 = [Fs, gs, gs]


def bracket(Q):
    return sp.log(1 + Q[1] / gs) + sp.log(1 + Q[2] / gs) - 2 * sp.log(1 + Q[0] / Fs)


def dJdx_closed(Q):
    return sp.exp(-x) / (6 * LN2) * bracket(Q)


# The closed form against sympy's derivative, for each anchor state.
for anchor in (dist(xa, 0), dist(xa, 1), dist(xa, 2), UNIFORM):
    dJ = sp.diff(jsd(dist(x, 0), anchor), x)
    closed = dJdx_closed(anchor).subs({Fs: f(x), gs: (1 - f(x)) / 2})
    for xv, xav in itertools.product((0.05, 0.5, 2.0, 6.0), (0.1, 1.5, 4.0)):
        pt = {x: sp.Float(xv, 40), xa: sp.Float(xav, 40)}
        assert abs((dJ - closed).subs(pt).evalf(35)) < sp.Float(10) ** -25
# The bracket for an anchor of type 1, split into two positive differences.
br1 = bracket([gA, FA, gA])
split1 = ((sp.log(1 + gA / gs) - sp.log(1 + gA / Fs))
          + (sp.log(1 + FA / gs) - sp.log(1 + gA / Fs)))
assert sp.simplify(br1 - split1) == 0
br2 = bracket([gA, gA, FA])
assert sp.simplify(br2 - split1) == 0
# Each difference is ln of a ratio, and ln is increasing: g < F gives
# 1 + g_A/g > 1 + g_A/F, and F_A >= g_A with g < F gives 1 + F_A/g > 1 + g_A/F.
assert sp.simplify((1 + gA / gs) - (1 + gA / Fs) - gA * (Fs - gs) / (Fs * gs)) == 0
assert sp.simplify((1 + FA / gs) - (1 + gA / Fs)
                   - ((FA - gA) / gs + gA * (Fs - gs) / (Fs * gs))) == 0
# The bracket for an anchor of type 0.
br0 = bracket([FA, gA, gA])
assert sp.simplify(br0 - 2 * (sp.log(1 + gA / gs) - sp.log(1 + FA / Fs))) == 0
# g_A/g - F_A/F = (F g_A - F_A g)/(F g), which has the sign of F/g - F_A/g_A.
assert sp.simplify(gA / gs - FA / Fs - (Fs * gA - FA * gs) / (Fs * gs)) == 0
# F/g is strictly increasing in x, and F > g for x > 0.
ratio_Fg = sp.simplify(f(x) / ((1 - f(x)) / 2))
assert sp.simplify(ratio_Fg - (3 * sp.exp(x) - 2)) == 0
assert sp.simplify(f(x) - (1 - f(x)) / 2 - (1 - sp.exp(-x))) == 0
print("3. length change: dJ/dx = (e^-x/(6 ln 2)) [ln(1+Q1/g) + ln(1+Q2/g) - "
      "2 ln(1+Q0/F)]; > 0 against another type or unresolved; sign of x - x_A "
      "against the same type (F/g = 3 e^x - 2)  [OK]")

# ---------------------------------------------------------------------------
# 4. The changed set, by count vectors.

a, b, c, e = sp.symbols("a b c e", positive=True, integer=True)


def changed(nA, nB, nC, nE):
    return (nA + nB == 2) != (nA + nC == 2) or (nA, nB, nC, nE) == (1, 1, 1, 1)


def C2(k):
    return k * (k - 1) / 2


S = (C2(a + b) * C2(c + e) + C2(a + c) * C2(b + e)
     - 2 * (C2(a) * C2(e) + a * b * c * e + C2(b) * C2(c)) + a * b * c * e)
vectors = [v for v in itertools.product(range(5), repeat=4) if sum(v) == 4 and changed(*v)]
for sizes in ((1, 1, 1, 5), (2, 3, 1, 7), (4, 2, 3, 9), (1, 5, 2, 3), (3, 3, 3, 3)):
    count = sum(icomb(sizes[0], v[0]) * icomb(sizes[1], v[1]) * icomb(sizes[2], v[2]) * icomb(sizes[3], v[3])
                for v in vectors)
    assert count == S.subs(dict(zip((a, b, c, e), sizes)))
print(f"4. the changed set ({len(vectors)} count vectors) has size S  [OK]")

# ---------------------------------------------------------------------------
# 5. An estimator from the changed set.
#
# Unbiased: E[(S/Q) * mean of n draws] = (S/Q) * (1/S) sum delta = (1/Q) sum delta.
# Variance of (S/Q) * mean: phi^2 v / n (draws with replacement).  A uniform
# sample of N has variance (phi (v + mu^2) - phi^2 mu^2) / N (section 2 of the
# sample-scaling derivation, with replacement).  Equal variance gives n.

phi, v, mu, n, N, c2 = sp.symbols("phi v mu n N c2", positive=True)
var_changed = phi ** 2 * v / n
var_uniform = (phi * (v + mu ** 2) - phi ** 2 * mu ** 2) / N
n_equal = sp.solve(sp.Eq(var_changed, var_uniform), n)[0]
n_equal_c = sp.simplify(n_equal.subs(v, c2 * mu ** 2))
assert sp.simplify(n_equal_c - N * phi * c2 / (c2 + 1 - phi)) == 0
assert sp.simplify(N * phi - n_equal_c - N * phi * (1 - phi) / (c2 + 1 - phi)) == 0
print("5. changed-set estimator: unbiased; equal variance at n = N phi c^2/(c^2 + 1 - phi) <= N phi  [OK]")
