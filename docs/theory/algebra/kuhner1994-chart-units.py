"""Derive the units of the two chart coordinate systems for the tree metric.

The two-dimensional chart carries a point in two coordinate systems relative to
three anchor trees at positions P1, P2, P3 in the plane:

    Cartesian   (x, y) = lambda1 P1 + lambda2 P2 + lambda3 P3
    barycentric (lambda1, lambda2), with lambda3 = 1 - lambda1 - lambda2

A "unit" means a different quantity in each system.  The premise is the tree
metric

    d^2 = (1 - w) * (1 - B / sqrt(A C)) + w * RF / (2 m - 6),

which kuhner1994-robinson1981-shared-taxa-metric.py shows to be a squared
Euclidean distance between vectors for trees on one taxon set (its result 3).
That script also shows that d is unchanged when the branch lengths of either
tree are scaled (result 5) and that d <= 1 (result 6).  So d is a
dimensionless distance, not a length in substitutions per site.

The result:

1. The Cartesian chart embeds the anchors so that in-plane Euclidean distance
   equals d.  Its induced metric is the identity, so one Cartesian unit is one
   unit of d.  This holds in the plane; a query off the plane keeps a residual
   z, and only sqrt(s^2 - z^2) lands in the chart.

2. The barycentric coordinates are dimensionless simplex weights.  Their induced
   metric is the Gram matrix of the anchor edge vectors, with entries in units
   of d^2.  A unit step along lambda1 spans the whole P3->P1 edge, that is d13
   units of d; a unit step along lambda2 spans d23 units of d.  The units are
   anisotropic and non-orthogonal.

No measured number enters.  The anchor distances d12, d13, d23 are free
symbols, and the results hold for every anchor triangle.

Ref: kuhner1994branch (clade branch score), robinson1981rf (bipartition
distance).  The embedding and the barycentric solve are
anchor_triangle.embed_anchor_triangle and anchor_triangle.barycentric; the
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
# 1. Cartesian chart: the embedding is isometric, so 1 Cartesian unit = 1 unit of d
#
# embed_anchor_triangle places the anchors by the law of cosines from their
# pairwise distances d12, d13, d23.
print("1. Cartesian coordinates carry the units of d")
d12, d13, d23 = sp.symbols("d12 d13 d23", positive=True)
P1 = sp.Matrix([0, 0])
P2 = sp.Matrix([d12, 0])
x3 = (d12 ** 2 + d13 ** 2 - d23 ** 2) / (2 * d12)
y3 = sp.sqrt(d13 ** 2 - x3 ** 2)
P3 = sp.Matrix([x3, y3])

# The embedding reproduces every pairwise distance exactly (squared, to keep the
# algebra rational), so Cartesian separation is the distance d.
_check("|P1-P2|^2 == d12^2", (P2 - P1).dot(P2 - P1) - d12 ** 2)
_check("|P1-P3|^2 == d13^2", (P3 - P1).dot(P3 - P1) - d13 ** 2)
_check("|P2-P3|^2 == d23^2", (P3 - P2).dot(P3 - P2) - d23 ** 2)

# The chart is the Euclidean plane itself, so its metric tensor is the identity:
# ds^2 = dx^2 + dy^2.  One Cartesian unit therefore equals one unit of d.  (In
# the plane only: an off-plane query keeps a residual z, and its in-plane
# distance to anchor i is sqrt(s_i^2 - z^2), not s_i.)
xq, yq = sp.symbols("x y", real=True)
X = sp.Matrix([xq, yq])
g_cart = X.jacobian([xq, yq]).T * X.jacobian([xq, yq])
_check("Cartesian metric is the identity (g_xx-1)", g_cart[0, 0] - 1)
_check("Cartesian metric is the identity (g_yy-1)", g_cart[1, 1] - 1)
_check("Cartesian metric is the identity (g_xy)", g_cart[0, 1])

# ---------------------------------------------------------------------------
# 2. Barycentric chart: dimensionless weights; metric = Gram of the anchor edges
#
# The forward map is affine: X(l1, l2) = P3 + l1 (P1 - P3) + l2 (P2 - P3).
# The induced (pullback) metric of the Euclidean plane is G = J^T J, where the
# Jacobian columns are the two anchor edge vectors.
print("2. Barycentric coordinates are dimensionless; metric = edge Gram matrix")
l1, l2 = sp.symbols("lambda1 lambda2", real=True)
Xb = P3 + l1 * (P1 - P3) + l2 * (P2 - P3)
J = Xb.jacobian([l1, l2])                 # columns: P1-P3, P2-P3
G = sp.simplify(J.T * J)                   # 2x2 induced metric, units of d^2

# The Gram entries are the anchor edge lengths and their law-of-cosines dot.
_check("G11 == d13^2  (|P3->P1|^2)", G[0, 0] - d13 ** 2)
_check("G22 == d23^2  (|P3->P2|^2)", G[1, 1] - d23 ** 2)
_check("G12 == (d13^2 + d23^2 - d12^2)/2", G[0, 1] - (d13 ** 2 + d23 ** 2 - d12 ** 2) / 2)

G_exact = sp.Matrix([
    [d13 ** 2, (d13 ** 2 + d23 ** 2 - d12 ** 2) / 2],
    [(d13 ** 2 + d23 ** 2 - d12 ** 2) / 2, d23 ** 2],
])
_check("simplified metric equals the exact edge-Gram form", G - G_exact)
print("   barycentric metric tensor G(d12, d13, d23), units of d^2:")
sp.pprint(G_exact)

# The line element in barycentric coordinates:
#   ds^2 = d13^2 dl1^2 + (d13^2 + d23^2 - d12^2) dl1 dl2 + d23^2 dl2^2
# A unit step in lambda1 (along the P3->P1 edge) spans sqrt(G11) = d13 units of
# d; a unit step in lambda2 spans sqrt(G22) = d23.  The conversion factor
# depends on the direction and on the triangle, unlike the isometric Cartesian
# chart.
dl1, dl2 = sp.symbols("dlambda1 dlambda2", real=True)
dl = sp.Matrix([dl1, dl2])
ds2_bary = sp.expand((dl.T * G * dl)[0])
ds2_ref = (d13 ** 2 * dl1 ** 2
           + (d13 ** 2 + d23 ** 2 - d12 ** 2) * dl1 * dl2
           + d23 ** 2 * dl2 ** 2)
_check("barycentric ds^2 matches the edge-length line element", ds2_bary - ds2_ref)

# The two barycentric axes are orthogonal only when G12 = 0, which is the law
# of cosines for a right angle at P3.
_check("G12 == 0 exactly when d12^2 == d13^2 + d23^2",
       G_exact[0, 1].subs(d12, sp.sqrt(d13 ** 2 + d23 ** 2)))

# The area element scales by sqrt(det G) = |det J| = 2 * (triangle area): a unit
# of barycentric area maps to twice the triangle's area in units of d^2.
detG = sp.simplify(G.det())
_check("det G == (det J)^2 (area scale)", detG - J.det() ** 2)

print("\nAll derivations verified.")
