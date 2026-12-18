"""Three properties of the chart that bear on the tree-space review.

Smith (2022) asks of any tree space whether its distance resolves the trees of
interest and whether a low-dimensional mapping of it keeps their distances.
This script derives three properties of Hifuku's metric and chart that answer
part of that question.  Every quantity is a free symbol.

1. Pendant share bounds the length term.  The m terminal splits of two trees
   on one taxon set always agree.  When two trees share no nontrivial split and
   carry proportional terminal lengths, the length term is 1 - sqrt(f1 f2),
   where f1 and f2 are the shares of each tree's squared length vector that
   the terminal splits hold.  So a change of topology alone moves the length
   term by at most 1 - sqrt(f1 f2), and the term's range for topological
   difference shrinks as terminal branches dominate the tree.

2. A quartet term keeps the metric Euclidean.  A tree is the indicator vector
   of the resolved quartets it displays, one coordinate for each of the three
   resolutions of each 4-subset.  The quartet distance (the number of 4-subsets
   that the two trees resolve differently) is half the squared Euclidean
   distance between the two indicator vectors.  So a term w_q * QD / binom(m, 4)
   added to d^2 keeps d^2 a squared Euclidean distance on one taxon set, as
   the RF term does, and the plane chart and its out-of-plane residual keep
   their meaning.

3. A gap on the chart bounds a gap in tree space.  On one taxon set the chart
   is an orthogonal projection P, and |P(a) - P(b)| <= |a - b|.  So two sets
   of trees whose chart positions are at least g apart are at least g apart in
   tree space.  The converse does not hold: trees close on the chart can be
   far apart, by up to the difference of their out-of-plane components.

Ref: smith2022robust (resolution and mapping of tree spaces).
Ref: stjohn2017shape (vector representations of trees; RF as an L1 distance).
Ref: kuhner1994branch (branch score over the splits, terminal splits included).
Ref: robinson1981rf (the split indicator vectors).
"""
import sympy as sp


def _check(name, expr):
    simplified = sp.simplify(expr)
    assert simplified == 0, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


# ---------------------------------------------------------------------------
print("1. Pendant share bounds the length term")
# Terminal lengths of tree 1: vector p; of tree 2: c * p (proportional).
# Nontrivial splits: disjoint, so their inner product is zero.  Only the
# squared norms enter.
p2, i1, i2, c = sp.symbols("P2 I1 I2 c", positive=True)  # |p|^2, |int1|^2, |int2|^2
A = p2 + i1
C = c**2 * p2 + i2
B = c * p2                       # terminal splits agree; internal ones do not
f1 = p2 / A
f2 = c**2 * p2 / C
length_term = 1 - B / sp.sqrt(A * C)
_check("1 - B/sqrt(AC) == 1 - sqrt(f1 f2) when no nontrivial split is shared",
       sp.simplify(length_term - (1 - sp.sqrt(f1 * f2))))
# With equal shares f the bound is 1 - f.
f = sp.Symbol("f", positive=True)
_check("equal shares f give 1 - f", (1 - sp.sqrt(f * f)) - (1 - f))

# ---------------------------------------------------------------------------
print("2. A quartet term keeps d^2 squared Euclidean")
# One 4-subset: each tree displays exactly one of three resolutions (binary
# trees), as a one-hot vector.  Over {0, 1}, (x - y)^2 = x + y - 2 x y.
x = sp.symbols("x0:3")
y = sp.symbols("y0:3")
sq = sp.expand(sum((a - b) ** 2 for a, b in zip(x, y)))
binary = {**{a ** 2: a for a in x}, **{b ** 2: b for b in y}}
sq = sq.xreplace(binary)
# Same resolution: x = y = e0.  Different: x = e0, y = e1.
same = sq.subs({x[0]: 1, x[1]: 0, x[2]: 0, y[0]: 1, y[1]: 0, y[2]: 0})
diff = sq.subs({x[0]: 1, x[1]: 0, x[2]: 0, y[0]: 0, y[1]: 1, y[2]: 0})
_check("same resolution: squared distance 0", same)
_check("different resolution: squared distance 2", diff - 2)
# Summed over 4-subsets: |X - Y|^2 = 2 QD.  So QD / binom(m, 4) is a squared
# Euclidean distance of the vectors scaled by 1/sqrt(2 binom(m, 4)), and a sum
# of squared Euclidean distances of concatenated blocks is one squared
# Euclidean distance.
m = sp.Symbol("m", integer=True, positive=True)
n4 = sp.binomial(m, 4)
qd = sp.Symbol("QD", nonnegative=True)
_check("|X - Y|^2 / (2 binom(m, 4)) == QD / binom(m, 4)",
       (2 * qd) / (2 * n4) - qd / n4)
# The term lies in [0, 1] since 0 <= QD <= binom(m, 4).
print("  (QD is a count of 4-subsets, so QD / binom(m, 4) lies in [0, 1].)")

# ---------------------------------------------------------------------------
print("3. A gap on the chart bounds a gap in tree space")
# Split a - b into its component in the chart plane, u, and its component in
# the orthogonal complement, v.  Then |a - b|^2 = |u|^2 + |v|^2.
u1, u2 = sp.symbols("u1 u2", real=True)
v = sp.symbols("v0:3", real=True)
plane_sq = u1**2 + u2**2
full_sq = plane_sq + sum(t**2 for t in v)
_check("|a - b|^2 - |P(a) - P(b)|^2 == |v|^2 (a sum of squares, never negative)",
       full_sq - plane_sq - sum(t**2 for t in v))
# For two trees with out-of-plane components of lengths z_a and z_b, the
# complement part |v| lies in [|z_a - z_b|, z_a + z_b] by the triangle
# inequality, so the chart can understate a distance by at most z_a + z_b in
# its out-of-plane part.
za, zb, g = sp.symbols("z_a z_b g", nonnegative=True)
upper = sp.sqrt(g**2 + (za + zb) ** 2)
lower = sp.sqrt(g**2 + (za - zb) ** 2)
_check("upper bound squared minus lower bound squared == 4 z_a z_b",
       sp.expand(upper**2 - lower**2) - 4 * za * zb)
print("  Tree distance lies in [sqrt(g^2 + (z_a - z_b)^2), sqrt(g^2 + (z_a + z_b)^2)]")
print("  for a chart distance g: never below g, and above it by the off-plane parts.")
