"""Bound the chart domain from the metric, and size the grid that covers it.

The niche grid has two free parameters, the cell width and the extent.  The
cell width has a lower bound from the step one topological move makes, derived
in kuhner1994-robinson1981-cell-resonance.py.  This script derives the extent.

The metric is

    d^2 = (1 - w) * (1 - B / sqrt(A C)) + w * RF / (2 m - 6)

over the m taxa two trees share, with A and C the squared lengths of the two
split-length vectors, B their inner product and RF the Robinson-Foulds count.
Its geometry and the bounds of its two terms are derived in
kuhner1994-robinson1981-shared-taxa-metric.py.  Both terms are bounded, so the
distance between any two trees is bounded, and every tree a survey can reach
lies within that distance of each anchor.  The reachable region of the chart is
therefore the intersection of three disks about the anchors, and the grid never
has to cover more than that.

The result, in four steps:

1. Each term lies in [0, 1].  Branch lengths are non-negative, so B is
   non-negative, and B <= sqrt(A C) by Lagrange's identity, so the length term
   1 - B / sqrt(A C) lies in [0, 1].  RF is at most 2(m - 3), which is what the
   topology term divides by.

2. So d^2 is a convex combination of two values in [0, 1], and d <= R = 1 for
   every w in [0, 1] and every m.

3. A barycentric coordinate is affine with gradient of size 1 / h_i, where h_i
   is the altitude from the matching anchor, so a point within R of every
   anchor satisfies

       1 - R / h_i  <=  lambda_i  <=  R / h_i,

   which spans 2 R / h_i - 1.

4. At the resonant cell w / (2 d h (m - 3)) of the companion script, a side of
   the window holds 2 d (m - 3) (2 R - h) / w cells.

The bound does not depend on where B_frac falls.  B_frac falling to its
threshold says the metric has stopped resolving two trees, not that they cannot
be placed, so a tree past it still lands inside the bound.

Every quantity here is symbolic.  The altitude h, the distance d of a gene from
an anchor and the shared taxon count m are properties of a chart and a gene;
code and documentation supply them and apply these relationships.

Ref: kuhner1994branch (branch score over one bipartition index).
Ref: robinson1981rf (the symmetric-difference count and its maximum 2(m - 3)).
The metric is hifuku.metric.branch_score.BranchScoreMetric; the barycentric gradient of
size 1 / h is checked in kuhner1994-robinson1981-cell-resonance.py.
"""
import sympy as sp


def _check(name, expr):
    simplified = sp.simplify(expr)
    ok = (simplified.is_zero_matrix if isinstance(simplified, sp.MatrixBase)
          else simplified == 0)
    assert ok, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


def _report(name, value):
    print(f"  {name} = {value}")


w = sp.Symbol("w", nonnegative=True)
m, RF = sp.symbols("m RF", positive=True)

print("1. Each term of the metric lies in [0, 1]")
print("-" * 70)

# cos = B / sqrt(A C) lies in [0, 1]: B >= 0 for non-negative lengths, and
# B <= sqrt(A C) by Lagrange's identity (shared-taxa-metric.py, step 6).
cos = sp.Symbol("cos", nonnegative=True)
length_term = 1 - cos
_report("length term at cos = 1 (parallel length vectors)",
        length_term.subs(cos, 1))
_report("length term at cos = 0 (no shared length)", length_term.subs(cos, 0))
_check("the length term is at most 1", length_term.subs(cos, 0) - 1)

topology_term = RF / (2 * m - 6)
_check("the topology term at its maximum RF = 2(m - 3) is 1",
       topology_term.subs(RF, 2 * (m - 3)) - 1)

print()
print("2. The largest distance between two trees")
print("-" * 70)

d_sq_max = (1 - w) * length_term.subs(cos, 0) + w * 1
_check("largest d^2 is 1 for every w", d_sq_max - 1)
R_value = sp.sqrt(d_sq_max)
_check("so R = 1", R_value - 1)
_check("R does not depend on m", sp.diff(R_value, m))
_check("R does not depend on w", sp.diff(R_value, w))

print()
print("3. The reachable window of a barycentric coordinate")
print("-" * 70)

R, h = sp.symbols("R h", positive=True)
# lambda_i is affine with |grad| = 1 / h_i.  It is 1 at the matching anchor and
# 0 on the opposite side.  A point within R of the matching anchor has
# lambda_i >= 1 - R / h_i, and a point within R of either other anchor has
# lambda_i <= R / h_i.
lo = 1 - R / h
hi = R / h
span = sp.simplify(hi - lo)
_report("window of lambda_i", (lo, hi))
_check("the span is 2R/h - 1", span - (2 * R / h - 1))
_check("its midpoint is 1/2 for every chart", sp.simplify((lo + hi) / 2) - sp.Rational(1, 2))
_report("window at R = 1", (lo.subs(R, 1), hi.subs(R, 1)))

print()
print("4. The cells a side of the window holds at the resonant cell")
print("-" * 70)

d = sp.Symbol("d", positive=True)
cell_resonant = w / (2 * d * h * (m - 3))
cells_per_side = sp.simplify(span / cell_resonant)
_report("cells per side", cells_per_side)
_check("cells per side is 2 d (m - 3) (2R - h) / w",
       cells_per_side - 2 * d * (m - 3) * (2 * R - h) / w)
_report("cells per side at R = 1", sp.simplify(cells_per_side.subs(R, 1)))
print()
print("  The count grows with the taxon count, because the resolution follows")
print("  the topological quantum while the domain does not move.")
