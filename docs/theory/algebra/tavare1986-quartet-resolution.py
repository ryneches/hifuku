"""How strongly a tree resolves one quartet: the form of the mapping f.

The quartet metric gives each quartet a distribution over the three branching
types of estabrook1985comparison, as a function f of a non-negative length x
of the quartet's central path.  This script derives the form of f for one
reading of x, a substitution count, under one idealization, which it states
and does not derive.

The metric does not use that reading.  It uses the tree-scaled length
x = x* c / cbar (endres2003metric-tavare1986-quartet-scale-and-rate.py), a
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
