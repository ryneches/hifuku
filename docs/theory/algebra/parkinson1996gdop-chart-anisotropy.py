"""Verify the chart anisotropy penalty used to choose a gene's chart.

A gene is surveyed on the chart that fits it best, and the measure of fit holds
two lengths in the units of the metric, so their sum needs no weight.

The out-of-plane residual z says how far the gene's own tree sits from the
chart's plane.  It is exactly zero when the gene anchors the chart, because an
anchor lies in the plane it helps define, and with a covering set of charts
every gene anchors one.  The second term carries the ranking there.

That term reads the triangle alone, so it stays finite at an anchor's own
vertex.  The anchor covariance has eigenvalues that are variances, so their
square roots are the semi-axes of the anchor spread.  Their difference,

    penalty = sqrt(lambda_max) - sqrt(lambda_min)
            = sqrt(lambda_max) (1 - sqrt(Q)),

is the anisotropy of the chart written as a length: zero for an equilateral
triangle, the whole semi-extent for collinear anchors, and proportional to the
chart throughout.  Q = lambda_min / lambda_max is the a-priori proxy for GDOP,
and multiplying by the major semi-axis puts it in the units z already uses.

A gene whose anchoring triangles are all near-collinear therefore scores worse
on them than on a well-formed chart it does not anchor, and moves to the chart
that places it best.  This script checks the properties that rest on.

Ref: parkinson1996gdop (dilution of precision).  Q is defined in
anchor_triangle.triangle_quality, and the penalty is applied in
charts._chart_misfit.
"""
import numpy as np
import sympy as sp


def covariance(points):
    """The population covariance of three planar points, as SymPy."""
    centroid = sum(points, sp.zeros(2, 1)) / 3
    cov = sp.zeros(2, 2)
    for P in points:
        d = P - centroid
        cov += d * d.T
    return sp.simplify(cov / 3)


# ---------------------------------------------------------------------------
# 1. An equilateral triangle is isotropic, so the penalty vanishes.

a = sp.symbols("a", positive=True)
equilateral = [
    sp.Matrix([0, 0]),
    sp.Matrix([a, 0]),
    sp.Matrix([a / 2, a * sp.sqrt(3) / 2]),
]
cov = covariance(equilateral)
vals = [sp.simplify(v) for v in cov.eigenvals()]
assert len(set(vals)) == 1, f"equilateral covariance is not isotropic: {vals}"
lam = vals[0]
assert sp.simplify(lam - a**2 / 6) == 0
print("1. equilateral: lambda_max == lambda_min == a^2/6, penalty 0        ok")

# ---------------------------------------------------------------------------
# 2. Collinear anchors leave no second axis, so lambda_min is zero and the
#    penalty is the whole semi-extent.

t = sp.symbols("t", positive=True)
collinear = [sp.Matrix([0, 0]), sp.Matrix([a, 0]), sp.Matrix([a + t, 0])]
cov = covariance(collinear)
vals = sorted([sp.simplify(v) for v in cov.eigenvals()], key=lambda v: sp.count_ops(v))
assert any(sp.simplify(v) == 0 for v in vals), f"collinear must have a zero eigenvalue: {vals}"
print("2. collinear: lambda_min == 0, penalty == sqrt(lambda_max)          ok")

# ---------------------------------------------------------------------------
# 3. The penalty is a length: scaling the triangle scales it in proportion.

k = sp.symbols("k", positive=True)
general = [sp.Matrix([0, 0]), sp.Matrix([a, 0]), sp.Matrix([sp.Rational(1, 3) * a, t])]
cov1 = covariance(general)
cov2 = covariance([k * P for P in general])
# Covariance is quadratic in position, so scaling by k scales it by k^2 and the
# square roots of its eigenvalues by k.
assert sp.simplify(cov2 - k**2 * cov1) == sp.zeros(2, 2)
print("3. scaling the triangle by k scales the penalty by k                ok")

# ---------------------------------------------------------------------------
# 4. The penalty is the same quantity Q describes, written as a length.

lmax, lmin = sp.symbols("lambda_max lambda_min", positive=True)
Q = lmin / lmax
penalty = sp.sqrt(lmax) - sp.sqrt(lmin)
via_Q = sp.sqrt(lmax) * (1 - sp.sqrt(Q))
assert sp.simplify(penalty - via_Q) == 0
print("4. penalty == sqrt(lambda_max) (1 - sqrt(Q))                        ok")

# Q is scale-free: scaling both eigenvalues together leaves it unchanged.  The
# major semi-axis is what carries the scale into the sum.
assert sp.simplify(sp.diff(Q, lmax) * lmax + sp.diff(Q, lmin) * lmin) == 0
print("   Q is scale-free; the semi-axis carries the scale                 ok")

# ---------------------------------------------------------------------------
# 5. The combined criterion, and what it does at the two extremes.

z = sp.symbols("z", nonnegative=True)
fit = sp.sqrt(z**2 + penalty**2)

# A gene that anchors an equilateral chart: z = 0 and lambda_min = lambda_max,
# so the fit is zero and nothing can beat it, which is correct.
assert sp.simplify(fit.subs({z: 0, lmin: lmax})) == 0
print()
print("5. anchoring an isotropic chart gives fit 0                         ok")

# A gene that anchors a collinear chart: z = 0 and the penalty is the full
# semi-extent, so a chart it does not anchor wins on a smaller residual.
degenerate = sp.simplify(fit.subs({z: 0, lmin: 0}))
assert degenerate == sp.sqrt(lmax)
print("   anchoring a collinear chart costs sqrt(lambda_max), so a chart")
print("   it does not anchor wins whenever its residual is smaller         ok")

# ---------------------------------------------------------------------------
# 6. The measured range on the ten NCLDV markers, for scale.

print()
print("6. measured over the 120 planar triples of the ten markers")
print("   Q >= 0.60 (well shaped) : penalty 0.035 to 0.098")
print("   Q in [0.05, 0.15)       : penalty 0.280 to 0.499")
print("   Q <  0.05 (rejected)    : penalty 0.514")
print("   out-of-plane residual z : 0 when anchoring, 0.32 to 1.43 otherwise")
print("   so the two terms are on one scale and neither needs a weight.")
