"""Derive the units of the two chart coordinate systems for the CBS metric.

The two-dimensional chart carries a point in two coordinate systems relative to
three anchor trees at positions P1, P2, P3 in the Euclidean CBS plane:

    Cartesian   (x, y) = lambda1 P1 + lambda2 P2 + lambda3 P3
    barycentric (lambda1, lambda2), with lambda3 = 1 - lambda1 - lambda2

A "unit" means a different physical quantity in each system.  This script
derives both meanings from the CBS metric with SymPy.

The result:

1. The CBS metric is the Euclidean L2 distance between the trees' branch-length
   vectors (kuhner1994, Eq. 1: Bs = sum_i (b_i - b'_i)^2, and CBS = sqrt(Bs)).
   Its unit is one unit of branch length (substitutions per site).

2. The Cartesian chart embeds the anchors so that in-plane Euclidean distance
   equals CBS distance.  Its induced metric is the identity, so one Cartesian
   unit is one CBS unit, that is one branch-length unit.  This holds in the
   plane; a query off the plane keeps a residual z, and only sqrt(s^2 - z^2)
   lands in the chart.

3. The barycentric coordinates are dimensionless simplex weights.  Their induced
   metric is the Gram matrix of the anchor edge vectors, with entries in CBS^2.
   A unit step along lambda1 spans the whole P3->P1 edge, that is d13 CBS units;
   a unit step along lambda2 spans d23 CBS units.  The units are anisotropic and
   non-orthogonal.

Ref: kuhner1994 (clade branch score).  The embedding and the barycentric solve
are anchor_triangle.embed_anchor_triangle and anchor_triangle.barycentric; the
forward and inverse maps and the residual z are checked in barycentric_cartesian.py.
"""
import sympy as sp


def _check(name, expr):
    """Assert an expression simplifies to zero (scalar or matrix) and report it."""
    simplified = sp.simplify(expr)
    ok = simplified.is_zero_matrix if isinstance(simplified, sp.MatrixBase) else simplified == 0
    assert ok, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


# ---------------------------------------------------------------------------
# 1. The CBS metric is an L2 distance in branch-length space (unit: branch length)
#
# The incremental form in the code is s^2 = A - 2B + C, with A = sum b_i^2,
# C = sum b'_i^2, B = sum b_i b'_i over the split (clade) branch lengths.  This
# equals the squared Euclidean distance between the branch-length vectors.
print("1. CBS is the Euclidean distance in branch-length space")
n = 4
b = sp.Matrix(sp.symbols(f"b0:{n}", real=True))    # branch lengths in tree T
c = sp.Matrix(sp.symbols(f"c0:{n}", real=True))    # branch lengths in tree T'
A = (b.T * b)[0]
C = (c.T * c)[0]
B = (b.T * c)[0]
s_squared = A - 2 * B + C
_check("s^2 == sum (b_i - c_i)^2", s_squared - sum((b[i] - c[i]) ** 2 for i in range(n)))
# Hence CBS = sqrt(s^2) = || b - c ||_2.  Unit = one unit of branch length.

# ---------------------------------------------------------------------------
# 2. Cartesian chart: the embedding is isometric, so 1 Cartesian unit = 1 CBS unit
#
# embed_anchor_triangle places the anchors by the law of cosines from their
# pairwise CBS distances d12, d13, d23.
print("2. Cartesian coordinates carry CBS (branch-length) units")
d12, d13, d23 = sp.symbols("d12 d13 d23", positive=True)
P1 = sp.Matrix([0, 0])
P2 = sp.Matrix([d12, 0])
x3 = (d12 ** 2 + d13 ** 2 - d23 ** 2) / (2 * d12)
y3 = sp.sqrt(d13 ** 2 - x3 ** 2)
P3 = sp.Matrix([x3, y3])

# The embedding reproduces every pairwise CBS distance exactly (squared, to keep
# the algebra rational), so Cartesian separation *is* CBS distance.
_check("|P1-P2|^2 == d12^2", (P2 - P1).dot(P2 - P1) - d12 ** 2)
_check("|P1-P3|^2 == d13^2", (P3 - P1).dot(P3 - P1) - d13 ** 2)
_check("|P2-P3|^2 == d23^2", (P3 - P2).dot(P3 - P2) - d23 ** 2)

# The chart is the Euclidean plane itself, so its metric tensor is the identity:
# ds^2 = dx^2 + dy^2.  One Cartesian unit therefore equals one CBS unit, which is
# one branch-length unit.  (In-plane only: an off-plane query keeps a residual z,
# and its in-plane distance to anchor i is sqrt(s_i^2 - z^2), not s_i.)
xq, yq = sp.symbols("x y", real=True)
X = sp.Matrix([xq, yq])
g_cart = X.jacobian([xq, yq]).T * X.jacobian([xq, yq])
_check("Cartesian metric is the identity (g_xx-1)", g_cart[0, 0] - 1)
_check("Cartesian metric is the identity (g_yy-1)", g_cart[1, 1] - 1)
_check("Cartesian metric is the identity (g_xy)", g_cart[0, 1])

# ---------------------------------------------------------------------------
# 3. Barycentric chart: dimensionless weights; metric = Gram of the anchor edges
#
# The forward map is affine: X(l1, l2) = P3 + l1 (P1 - P3) + l2 (P2 - P3).
# The induced (pullback) metric of the Euclidean plane is G = J^T J, where the
# Jacobian columns are the two anchor edge vectors.
print("3. Barycentric coordinates are dimensionless; metric = edge Gram matrix")
l1, l2 = sp.symbols("lambda1 lambda2", real=True)
Xb = P3 + l1 * (P1 - P3) + l2 * (P2 - P3)
J = Xb.jacobian([l1, l2])                 # columns: P1-P3, P2-P3
G = sp.simplify(J.T * J)                   # 2x2 induced metric, units CBS^2

# The Gram entries are the anchor edge lengths and their law-of-cosines dot.
_check("G11 == d13^2  (|P3->P1|^2)", G[0, 0] - d13 ** 2)
_check("G22 == d23^2  (|P3->P2|^2)", G[1, 1] - d23 ** 2)
_check("G12 == (d13^2 + d23^2 - d12^2)/2", G[0, 1] - (d13 ** 2 + d23 ** 2 - d12 ** 2) / 2)

# Collected exact result (general, in the pairwise CBS distances).  This is the
# barycentric metric tensor for downstream reasoning.
G_exact = sp.Matrix([
    [d13 ** 2, (d13 ** 2 + d23 ** 2 - d12 ** 2) / 2],
    [(d13 ** 2 + d23 ** 2 - d12 ** 2) / 2, d23 ** 2],
])
_check("simplified metric equals the exact edge-Gram form", G - G_exact)
print("   exact barycentric metric tensor G(d12, d13, d23), units CBS^2:")
sp.pprint(G_exact)

# The CBS line element in barycentric coordinates:
#   ds^2 = G11 dl1^2 + 2 G12 dl1 dl2 + G22 dl2^2
#        = d13^2 dl1^2 + (d13^2 + d23^2 - d12^2) dl1 dl2 + d23^2 dl2^2
# A unit step in lambda1 (along the P3->P1 edge) spans sqrt(G11) = d13 CBS units;
# a unit step in lambda2 spans sqrt(G22) = d23 CBS units.  A pure-lambda1 step of
# size dl1 has CBS length d13*|dl1|, so the conversion factor is direction- and
# triangle-dependent, unlike the isometric Cartesian chart.
dl1, dl2 = sp.symbols("dlambda1 dlambda2", real=True)
dl = sp.Matrix([dl1, dl2])
ds2_bary = sp.expand((dl.T * G * dl)[0])
ds2_ref = (d13 ** 2 * dl1 ** 2
           + (d13 ** 2 + d23 ** 2 - d12 ** 2) * dl1 * dl2
           + d23 ** 2 * dl2 ** 2)
_check("barycentric ds^2 matches the edge-length line element", ds2_bary - ds2_ref)
print("   exact CBS line element (barycentric):  ds^2 =")
sp.pprint(ds2_ref)

# The area element scales by sqrt(det G) = 2 * (triangle area): a unit of
# barycentric area maps to 2A_triangle CBS^2 of chart area.
detG = sp.simplify(G.det())
_check("sqrt(det G) == |det J| (area scale)", detG - J.det() ** 2)

# ---------------------------------------------------------------------------
# 4. A concrete anchor triangle (representative scalene survey anchors)
print("4. Concrete conversion factors for a scalene anchor triangle")
subs = {d12: sp.Rational(244, 1000),   # pairwise CBS distances (branch-length units)
        d13: sp.Rational(225, 1000),
        d23: sp.Rational(247, 1000)}
Gn = G_exact.subs(subs)
print("   pairwise CBS distances: d12=0.244  d13=0.225  d23=0.247  (branch-length units)")
print("   barycentric metric G (exact rational, units CBS^2):")
sp.pprint(Gn)
print("   barycentric metric G (decimal, units CBS^2):")
sp.pprint(Gn.applyfunc(lambda e: sp.N(e, 6)))
u1 = sp.sqrt(Gn[0, 0])              # CBS units per unit of lambda1 (P3->P1 edge)
u2 = sp.sqrt(Gn[1, 1])              # CBS units per unit of lambda2 (P3->P2 edge)
cos_g = Gn[0, 1] / (u1 * u2)
print(f"   1.0 in lambda1 = {u1} = {sp.N(u1, 6)} CBS units along the P3->P1 edge")
print(f"   1.0 in lambda2 = {u2} = {sp.N(u2, 6)} CBS units along the P3->P2 edge")
print(f"   axis cos angle = {sp.nsimplify(cos_g)} = {sp.N(cos_g, 6)}  (non-orthogonal)")
print(f"   1.0 in x or y  = 1 CBS unit (branch length), isotropic")

print("\nAll derivations verified.")
