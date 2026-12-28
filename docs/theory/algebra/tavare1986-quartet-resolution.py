"""How strongly a tree resolves one quartet: the form of the mapping f.

The quartet metric gives each quartet a distribution over the three branching
types of estabrook1985comparison, as a function f of a non-negative length x
of the quartet's central path.  This script derives the form of f for one
reading of x, a substitution count, under one idealization, which it states
and does not derive.

The metric does not use that reading.  It uses the tree-scaled length
x = k c / s (endres2003metric-tavare1986-quartet-scale-and-rate.py), a
ratio of lengths of one tree, which counts no substitutions.  For that x the
derivation below motivates the form of f and does not derive it: f is a
declared mapping.  What the metric needs from f holds for every x >= 0 and is
checked in section 3: f(0) = 1/3, so a quartet with no central length has the
uniform distribution; f rises smoothly and strictly to 1; and the three
entries sum to 1.

The derivation for the count reading.  A tree with branch lengths gives each
quartet a central path of length c, in expected substitutions per site.  The
gene's alignment has L sites.

Result:

    pi[type the tree asserts] = f(x),   pi[each other type] = (1 - f(x)) / 2,
    x = c * L,
    f(x) = 1 - (2/3) * exp(-x).

The derivation:

  1. Under the Jukes-Cantor model (tavare1986 Example 2.1), every state leaves
     at the same rate.  With the time scale set to one expected substitution per
     unit length, that rate is 1.  The substitutions on a path of length c at
     one site are then a Poisson process, and none occur with probability
     exp(-c).
  2. Sites are independent, so no substitution falls on the central path at any
     of the L sites with probability exp(-c L) = exp(-x).
  3. IDEALIZATION, NOT DERIVED.  If no substitution falls on the central path,
     the alignment holds nothing that separates the three types, and all three
     are equally probable.  If at least one falls, the alignment identifies the
     type that the tree asserts.  This ignores substitutions on the central path
     that later changes on pendant paths hide, and parallel changes that mimic
     a wrong type.
  4. Mixing the two cases gives f(x) = exp(-x) / 3 + (1 - exp(-x)).

The script also shows that a reversible model whose states leave at different
rates resolves at most as strongly as Jukes-Cantor for the same mean count, so
f is the most resolving member of the family that the idealization allows.

Section 5 places the distributions on the sphere.  The map p -> sqrt(p) sends
every distribution over the three types to the positive octant of the unit
sphere in R^3, with the certain distribution of type t at the unit vector e_t,
so the three types are orthogonal.  On the sphere, the Fisher information
metric of the distributions is 4 times the round metric, so the Fisher-Rao
distance is twice the angle between two points.  The distributions that f
gives lie on three great-circle arcs, one from the uniform point
u = (1, 1, 1)/sqrt(3) to each corner.  A quartet at scaled length x sits at
the angle theta(x) from u, with

    cos theta(x) = (sqrt(f) + sqrt(2 (1 - f))) / sqrt(3),

which rises from 0 at x = 0 to arccos(1/sqrt(3)) as x grows.  The Fisher
information with respect to ln x is 4 (d theta / d ln x)^2: it is the squared
speed of the point along its arc, per unit relative change of x, so x* of
endres2003metric-tavare1986-quartet-scale-and-rate.py is the scaled length
at which the point moves fastest.  For two nearby distributions, the
Jensen-Shannon divergence in nats is half the squared angle between their
points.

Ref: wootters1981statistical (Eq. 10: the statistical distance between two
     distributions is the angle between the unit vectors sqrt(p) on the
     sphere).

Ref: tavare1986 (continuous-time Markov chain on states, Eq. 2.7-2.8; the
     Jukes-Cantor model, Example 2.1).
Ref: estabrook1985comparison (the three branching types and the unresolved
     type, p. 196).
"""
import sympy as sp

t, c, x = sp.symbols("t c x", nonnegative=True)
L = sp.Symbol("L", positive=True, integer=True)

# ---------------------------------------------------------------------------
# 1. Jukes-Cantor: every state leaves at rate 1.

a = sp.Rational(1, 3)
Q = sp.Matrix(4, 4, lambda i, j: a if i != j else -3 * a)
pi = sp.Matrix([sp.Rational(1, 4)] * 4)
assert Q * sp.ones(4, 1) == sp.zeros(4, 1)                    # tavare1986 (2.8)
exit_rate = [-Q[i, i] for i in range(4)]
assert all(r == 1 for r in exit_rate)
assert sum(pi[i] * exit_rate[i] for i in range(4)) == 1       # one per unit length

# The holding time in a state is exponential with the exit rate, so no event in
# time t has probability exp(-t).  An event can return to the start state, so
# the probability to be in the start state at t is at least that.
P = sp.simplify((Q * t).exp())                                 # tavare1986 (2.7)
p_stay = sp.simplify(P[0, 0])
assert sp.simplify(p_stay - (sp.Rational(1, 4) + sp.Rational(3, 4) * sp.exp(-4 * t / 3))) == 0
# With u = exp(-t/3) in (0, 1], the gap is a polynomial in u with a double root
# at u = 1 and a factor that has no real root, so it is never negative.
u = sp.Symbol("u", positive=True)
gap_u = sp.Rational(1, 4) + sp.Rational(3, 4) * u ** 4 - u ** 3
assert sp.simplify(gap_u.subs(u, sp.exp(-t / 3)) - (p_stay - sp.exp(-t))) == 0
assert sp.expand(gap_u - (u - 1) ** 2 * (3 * u ** 2 + 2 * u + 1) / 4) == 0
assert sp.discriminant(3 * u ** 2 + 2 * u + 1, u) < 0
print("1. Jukes-Cantor: every exit rate is 1; no event in t has probability "
      "exp(-t); P_stay(t) = 1/4 + 3/4 exp(-4t/3) >= exp(-t)  [OK]")

# ---------------------------------------------------------------------------
# 2. L independent sites.

no_event = sp.exp(-c) ** L
assert sp.simplify(sp.powsimp(no_event, force=True) - sp.exp(-c * L)) == 0
print("2. no substitution on the central path at any of L sites: "
      "exp(-c L) = exp(-x)  [OK]")

# ---------------------------------------------------------------------------
# 3. The idealization and the mapping.

f = sp.exp(-x) * sp.Rational(1, 3) + (1 - sp.exp(-x)) * 1
f = sp.simplify(f)
assert sp.simplify(f - (1 - sp.Rational(2, 3) * sp.exp(-x))) == 0
assert f.subs(x, 0) == sp.Rational(1, 3)                       # unresolved
assert sp.limit(f, x, sp.oo) == 1                              # fully resolved
fp = sp.diff(f, x)
assert sp.simplify(fp - sp.Rational(2, 3) * sp.exp(-x)) == 0   # increasing
assert fp.subs(x, 0) == sp.Rational(2, 3)                      # smooth at 0
dist = [f, (1 - f) / 2, (1 - f) / 2]
assert sp.simplify(sum(dist) - 1) == 0
print("3. f(x) = 1 - (2/3) exp(-x): f(0) = 1/3, f -> 1, f' = (2/3) exp(-x) > 0, "
      "the three entries sum to 1  [OK]")

# ---------------------------------------------------------------------------
# 4. Unequal exit rates resolve less, for the same mean count.
#
# A reversible model with stationary frequencies pi_i and exit rates r_i, scaled
# so that sum(pi_i r_i) = 1, leaves no event on a path of length t, from a
# stationary start, with probability sum(pi_i exp(-r_i t)).  exp(-r t) is convex
# in r, so by Jensen's inequality that sum is at least exp(-t).  Two states show
# the gap, which is zero only when the rates are equal.

p1, r1 = sp.symbols("p1 r1", positive=True)
p2 = 1 - p1
r2 = (1 - p1 * r1) / p2                                        # mean rate is 1
no_event_2 = p1 * sp.exp(-r1 * t) + p2 * sp.exp(-r2 * t)
assert sp.simplify(no_event_2.subs(r1, 1) - sp.exp(-t)) == 0   # equal rates
second = sp.diff(sp.exp(-sp.Symbol("r") * t), sp.Symbol("r"), 2)
assert sp.simplify(second - t ** 2 * sp.exp(-sp.Symbol("r") * t)) == 0
print("4. unequal exit rates: no-event probability sum(pi_i exp(-r_i t)) >= "
      "exp(-t) by convexity; equal rates give equality  [OK]")

# ---------------------------------------------------------------------------
# 5. The distributions on the sphere.
#
# sqrt(p) has unit length because the entries of p sum to 1, and the certain
# distributions of the three types go to the orthogonal unit vectors e_t.  The
# Fisher information metric sum(dp_t^2 / p_t) equals 4 sum(d sqrt(p_t))^2, four
# times the round metric of the sphere.

s1, s2 = sp.symbols("s1 s2", positive=True)
s3 = sp.sqrt(1 - s1 ** 2 - s2 ** 2)
ds1, ds2 = sp.symbols("ds1 ds2", real=True)
ds3 = sp.diff(s3, s1) * ds1 + sp.diff(s3, s2) * ds2
sq = [s1, s2, s3]
dsq = [ds1, ds2, ds3]
fisher_metric = sum((2 * sq[i] * dsq[i]) ** 2 / sq[i] ** 2 for i in range(3))
round_metric = sum(dsq[i] ** 2 for i in range(3))
assert sp.simplify(fisher_metric - 4 * round_metric) == 0

# The distribution of type 0 maps to v = (sqrt(f), b, b) with b = sqrt((1-f)/2).
# v is orthogonal to (0, 1, -1), so it lies in the plane of e_0 and (0, 1, 1),
# which holds u and passes through the origin: a great circle through u and e_0.
v = sp.Matrix([sp.sqrt(dist[0]), sp.sqrt(dist[1]), sp.sqrt(dist[2])])
assert sp.simplify(v.dot(v) - 1) == 0
assert sp.simplify(v.dot(sp.Matrix([0, 1, -1]))) == 0
u = sp.Matrix([1, 1, 1]) / sp.sqrt(3)
cos_theta = sp.simplify(v.dot(u))
assert sp.simplify(cos_theta - (sp.sqrt(f) + sp.sqrt(2 * (1 - f))) / sp.sqrt(3)) == 0
assert sp.simplify(cos_theta.subs(x, 0) - 1) == 0               # at u
assert sp.simplify(sp.limit(cos_theta, x, sp.oo) - 1 / sp.sqrt(3)) == 0  # at e_0

# The speed along the arc.  With w = exp(-x), the Fisher information of the
# family with respect to x is sum((dp_t/dx)^2 / p_t), and with respect to ln x
# it is x^2 times that.  The angular speed follows from
# (d theta/dx)^2 = (d cos theta/dx)^2 / (1 - cos^2 theta).
w = sp.Symbol("w", positive=True)
info_x = sum(sp.diff(p_t, x) ** 2 / p_t for p_t in dist)
speed_sq = sp.diff(cos_theta, x) ** 2 / (1 - cos_theta ** 2)
gap = (info_x - 4 * speed_sq).subs(sp.exp(-x), w)
gap = sp.simplify(sp.radsimp(sp.together(gap)))
assert gap == 0

# The divergence of two nearby distributions.  For p and p + eps*d, with the
# entries of d summing to 0, the Jensen-Shannon divergence in nats is, to
# second order in eps, one eighth of the Fisher metric, so one half of the
# squared distance between the two points sqrt(p) on the sphere, which to that
# order is the squared angle between them.
q1, q2, e1, e2, eps = sp.symbols("q1 q2 e1 e2 eps", positive=True)
P = [q1, q2, 1 - q1 - q2]
D = [e1, e2, -e1 - e2]
R = [P[i] + eps * D[i] for i in range(3)]
M = [(P[i] + R[i]) / 2 for i in range(3)]
jsd_nats = sum(P[i] * sp.log(P[i] / M[i]) + R[i] * sp.log(R[i] / M[i])
               for i in range(3)) / 2
leading = sp.series(jsd_nats, eps, 0, 3).removeO()
chord_sq = sum((sp.diff(sp.sqrt(P[i] + eps * D[i]), eps).subs(eps, 0)) ** 2
               for i in range(3)) * eps ** 2
assert sp.simplify(leading - chord_sq / 2) == 0
print("5. sqrt(p) lies on the unit sphere with the types at orthogonal e_t; "
      "Fisher metric = 4 x round metric; each type's distributions lie on the "
      "great circle through u and e_t; cos theta = (sqrt f + sqrt(2(1-f)))/sqrt 3; "
      "I(ln x) = 4 (d theta / d ln x)^2; for nearby distributions JSD = (angle)^2 / 2 "
      "nats  [OK]")
