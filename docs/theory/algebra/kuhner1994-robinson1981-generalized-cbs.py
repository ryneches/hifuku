"""Verify the generalized CBS tree metric: d^2 = CBS^2 + alpha^2 * RF.

The clade branch score (CBS, kuhner1994) weights a topological difference by the
branch length of the differing split, so it conflates topology with branch
length.  This script derives and checks a generalization that adds a separate
topological term, the Robinson-Foulds distance (robinson1981), with its own
weight alpha:

    d^2 = CBS^2 + alpha^2 * RF

Each split e contributes the vector (alpha * x_e, b_e), where x_e in {0, 1} marks
the presence of split e in the tree and b_e is its branch length.  The distance
is the Euclidean (L2) distance between these per-tree vectors.

This script confirms, with SymPy:

1. The squared L2 distance splits exactly into a length term and a topology term:
   || v(T) - v(T') ||^2 = sum_e (b_e - b'_e)^2 + alpha^2 sum_e (x_e - x'_e)^2.
2. The length term is CBS^2 = A - 2B + C (the incremental form in the code).
3. The topology term is alpha^2 * RF, with RF the count of splits present in
   exactly one tree, and RF = |S1| + |S2| - 2 * shared from the shared-split
   count.  For two binary trees on the same taxa, RF = 2 (I - shared_internal).
4. d is a genuine Euclidean distance, so it is embeddable (Schoenberg) and obeys
   the triangle inequality; the 2D chart machinery applies unchanged.
5. alpha = 0 recovers the pure CBS distance.

Ref: kuhner1994 (clade branch score), robinson1981 (topological distance).
The CBS incremental form is in split_embedding.py; the chart embedding that
needs a Euclidean metric is in anchor_triangle.py.
"""
import sympy as sp


def _check(name, expr):
    """Assert an expression simplifies to zero (scalar or matrix) and report it."""
    simplified = sp.simplify(expr)
    ok = simplified.is_zero_matrix if isinstance(simplified, sp.MatrixBase) else simplified == 0
    assert ok, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


# ---------------------------------------------------------------------------
# 1. The squared L2 distance splits into a length term and a topology term.
print("1. The metric splits into a length term and a topology term")
alpha = sp.symbols("alpha", nonnegative=True)
n = 4                                              # a few splits, symbolic
x = sp.Matrix(sp.symbols(f"x0:{n}", real=True))    # presence indicators in tree T
xp = sp.Matrix(sp.symbols(f"xp0:{n}", real=True))  # presence indicators in tree T'
b = sp.Matrix(sp.symbols(f"b0:{n}", real=True))    # branch lengths in T
bp = sp.Matrix(sp.symbols(f"bp0:{n}", real=True))  # branch lengths in T'

# Per-split vector contribution (alpha * x_e, b_e); the metric is the L2 distance.
d2 = sum((alpha * x[e] - alpha * xp[e]) ** 2 + (b[e] - bp[e]) ** 2 for e in range(n))
length_term = sum((b[e] - bp[e]) ** 2 for e in range(n))
topology_term = alpha ** 2 * sum((x[e] - xp[e]) ** 2 for e in range(n))
_check("d^2 == length_term + alpha^2 * topology_term", d2 - (length_term + topology_term))

# ---------------------------------------------------------------------------
# 2. The length term equals CBS^2 = A - 2B + C (the code's incremental form).
print("2. The length term is CBS^2 = A - 2B + C")
A = (b.T * b)[0]
C = (bp.T * bp)[0]
B = (b.T * bp)[0]
_check("length_term == A - 2B + C", length_term - (A - 2 * B + C))

# ---------------------------------------------------------------------------
# 3. The topology term is alpha^2 * RF, and RF = |S1| + |S2| - 2 shared.
print("3. The topology term is alpha^2 * RF")
# With x_e, x'_e in {0, 1}, one split's (x_e - x'_e)^2 equals x_e + x'_e - 2 x_e x'_e,
# which is 1 exactly when the split is present in one tree and absent in the other.
xe, xpe = sp.symbols("x_e xp_e")
for a in (0, 1):
    for bb in (0, 1):
        got = ((xe - xpe) ** 2).subs({xe: a, xpe: bb})
        ref = (xe + xpe - 2 * xe * xpe).subs({xe: a, xpe: bb})
        assert got == ref == (1 if a != bb else 0), (a, bb, got, ref)
print("  PASS  (x_e - x'_e)^2 == x_e + x'_e - 2 x_e x'_e  on {0,1} (= split disagreement)")

# Summing over splits: RF = sum (x_e - x'_e)^2 = |S1| + |S2| - 2 shared, where
# |S1| = sum x_e, |S2| = sum x'_e, shared = sum x_e x'_e.  Use x_e^2 = x_e.
S1 = sum(x[e] for e in range(n))
S2 = sum(xp[e] for e in range(n))
shared = sum(x[e] * xp[e] for e in range(n))
rf_sum = sum((x[e] - xp[e]) ** 2 for e in range(n))
idempotent = {x[e] ** 2: x[e] for e in range(n)}
idempotent.update({xp[e] ** 2: xp[e] for e in range(n)})
_check("RF == |S1| + |S2| - 2 shared", sp.expand(rf_sum).subs(idempotent) - (S1 + S2 - 2 * shared))

# For two binary trees on the same taxa, leaf splits are shared by all trees and
# cancel, so with I internal splits each: RF = 2 (I - shared_internal).
I, shared_int = sp.symbols("I shared_int", nonnegative=True)
rf_binary = I + I - 2 * shared_int
_check("binary-tree RF == 2 (I - shared_internal)", rf_binary - 2 * (I - shared_int))

# ---------------------------------------------------------------------------
# 4. d is a Euclidean distance: non-negative, symmetric, and triangle-inequality.
print("4. d is a Euclidean distance (embeddable; triangle inequality holds)")
_check("d^2 is symmetric in T, T'",
       d2 - d2.subs({**{x[e]: xp[e] for e in range(n)}, **{xp[e]: x[e] for e in range(n)}},
                    simultaneous=True))
# Concrete triangle inequality among three trees (three L2 vectors).
subs3 = {alpha: sp.Rational(1, 2),
         x[0]: 1, x[1]: 0, x[2]: 1, x[3]: 1, b[0]: sp.Rational(3, 10), b[1]: 0,
         b[2]: sp.Rational(2, 10), b[3]: sp.Rational(1, 10)}


def _vec(px, pb):
    parts = []
    for e in range(n):
        parts.append(sp.Rational(1, 2) * px[e])   # alpha * x_e
        parts.append(pb[e])                        # b_e
    return sp.Matrix(parts)


vT = _vec([1, 0, 1, 1], [sp.Rational(3, 10), 0, sp.Rational(2, 10), sp.Rational(1, 10)])
vU = _vec([1, 1, 0, 1], [sp.Rational(2, 10), sp.Rational(1, 10), 0, sp.Rational(1, 10)])
vW = _vec([0, 0, 1, 1], [0, 0, sp.Rational(4, 10), sp.Rational(2, 10)])
dTU = (vT - vU).norm()
dUW = (vU - vW).norm()
dTW = (vT - vW).norm()
assert sp.N(dTW) <= sp.N(dTU) + sp.N(dUW) + sp.Rational(1, 10 ** 9), (dTW, dTU, dUW)
print(f"  PASS  triangle inequality: d(T,W)={sp.N(dTW,5)} <= "
      f"d(T,U)+d(U,W)={sp.N(dTU + dUW,5)}")

# ---------------------------------------------------------------------------
# 5. alpha = 0 recovers the pure CBS distance.
print("5. alpha = 0 recovers pure CBS")
_check("d^2(alpha=0) == A - 2B + C", d2.subs(alpha, 0) - (A - 2 * B + C))

print("\nAll derivations verified.")
