"""Verify the barycentric <-> Cartesian conversions and the out-of-plane residual.

The chart carries two coordinate systems for a point relative to three anchors
P1, P2, P3 in the Euclidean chart plane:

    barycentric (lambda1, lambda2), with lambda3 = 1 - lambda1 - lambda2
    Cartesian   (x, y) = lambda1 P1 + lambda2 P2 + lambda3 P3

This script confirms, with SymPy:

1. The forward map sends the barycentric corners to the anchors:
   (1,0) -> P1, (0,1) -> P2, (0,0) -> P3.
2. cartesian_to_barycentric is the exact inverse of barycentric_to_cartesian.
3. The out-of-plane residual z, solved by trilateration from the three tree
   distances, recovers the true perpendicular distance of a query from the
   anchor plane.

These back the conversions in hifuku/utils.py.  No source paper; the geometry is
barycentric coordinates and multilateration (see anchor_triangle.barycentric).
"""
import sympy as sp

p1x, p1y, p2x, p2y, p3x, p3y = sp.symbols("p1x p1y p2x p2y p3x p3y", real=True)
lam1, lam2 = sp.symbols("lambda1 lambda2", real=True)

P1 = sp.Matrix([p1x, p1y])
P2 = sp.Matrix([p2x, p2y])
P3 = sp.Matrix([p3x, p3y])

# --- 1. Forward map and the corner images -----------------------------------
lam3 = 1 - lam1 - lam2
X = lam1 * P1 + lam2 * P2 + lam3 * P3

assert sp.simplify(X.subs({lam1: 1, lam2: 0}) - P1) == sp.zeros(2, 1)
assert sp.simplify(X.subs({lam1: 0, lam2: 1}) - P2) == sp.zeros(2, 1)
assert sp.simplify(X.subs({lam1: 0, lam2: 0}) - P3) == sp.zeros(2, 1)
print("1. forward corners: (1,0)->P1, (0,1)->P2, (0,0)->P3  OK")

# --- 2. Inverse map (cartesian_to_barycentric) is the true inverse ----------
# [lam1, lam2]^T = M^{-1} (X - P3),  M = [P1 - P3 | P2 - P3]  (columns)
M = sp.Matrix.hstack(P1 - P3, P2 - P3)
rec = M.inv() * (X - P3)
assert sp.simplify(rec[0] - lam1) == 0
assert sp.simplify(rec[1] - lam2) == 0
print("2. cartesian_to_barycentric o barycentric_to_cartesian = identity  OK")

# --- 3. Out-of-plane residual from tree distances ---------------------------
# A query at in-plane position (xx, xy) lifted a perpendicular distance h off the
# plane has squared distance s_i^2 = |X - Pi|^2 + h^2 to each anchor.  The
# trilateration cancels |X|^2 to a 2x2 linear system, solves for X, and reads
# c = |X - P1|^2 - s1^2.  We confirm c = -h^2, so z = sqrt(max(0, -c)) = h.
xx, xy, h = sp.symbols("xx xy h", real=True)
Xq = sp.Matrix([xx, xy])
s1sq = (Xq - P1).dot(Xq - P1) + h**2
s2sq = (Xq - P2).dot(Xq - P2) + h**2
s3sq = (Xq - P3).dot(Xq - P3) + h**2

rhs = sp.Matrix([
    (P2.dot(P2) - P1.dot(P1)) - (s2sq - s1sq),
    (P3.dot(P3) - P1.dot(P1)) - (s3sq - s1sq),
])
A_mat = 2 * sp.Matrix([[ (P2 - P1)[0], (P2 - P1)[1] ],
                       [ (P3 - P1)[0], (P3 - P1)[1] ]])
X_rec = A_mat.inv() * rhs
assert sp.simplify(X_rec[0] - xx) == 0
assert sp.simplify(X_rec[1] - xy) == 0

c = (X_rec - P1).dot(X_rec - P1) - s1sq
assert sp.simplify(c + h**2) == 0          # c = -h^2
print("3. trilateration recovers X; residual c = -h^2, so z = h  OK")

print("\nAll barycentric/Cartesian identities verified.")
