"""Verify that the branch score of a tree with itself is zero.

The squared branch score over merged split-length vectors is an L2 distance:

    d^2 = sum_K (l1[K] - l2[K])^2

The implementation expands it, because the device keeps A and B per node and
updates them in O(1) per move rather than rescanning the splits:

    d^2 = A - 2B + C,   A = sum l1^2,  B = sum l1 l2,  C = sum l2^2

The argument runs:

1. The expanded form equals the direct form in exact arithmetic.
2. So the self-distance d(t, t) is zero in exact arithmetic.
3. In floating point the host form is also exactly zero for a self-pair,
   provided A, B and C are accumulated by one method over the same terms in
   the same order.  Each term of B then equals the matching term of A, so the
   three sums are the same float, and each step of A - 2B + C is exact:
   2B is a doubling, A - 2A is exact by Sterbenz's lemma, and -A + A is zero.
   Two different methods, for example a compensated sum for A and a plain loop
   for B, can round to floats that differ, and the result is then a small
   number that is not zero.  The host sums all three with Python's sum, which
   for floats uses compensated summation.
4. The device updates A and B incrementally and cannot hold that condition,
   so it reads a squared distance below tau (A + C) as zero.  A tolerance
   relative to A + C is unchanged when every branch length is scaled, so one
   tau serves trees of any size.

No measured number enters.  Branch lengths, the scale factor and tau are free
symbols, and tau is not fixed by the theory: it must lie above the rounding of
the device sums and below the smallest real change a move makes.  Its value and
the measurements that place it are in the comment on _BRANCH_SCORE_SNAP in
constants.py.

Ref: kuhner1994branch (branch score).
Ref: higham2002accuracy (section 2.5, p. 45, Theorem 2.5, Sterbenz: if
y/2 <= x <= 2y then fl(x - y) = x - y, assuming x - y does not underflow;
section 4.3, p. 85, eq. 4.10: compensated summation with the
corrections accumulated separately, the variant of Kielbasinski and of
Neumaier that CPython uses).  The implementation is in metric/branch_score.py.
"""
import sympy as sp


def _check(name, expr):
    assert sp.simplify(expr) == 0, f"{name}: expected 0, got {sp.simplify(expr)}"
    print(f"  PASS  {name}")


n = 6
l1 = sp.symbols(f"l1_0:{n}", positive=True)
l2 = sp.symbols(f"l2_0:{n}", positive=True)

direct = sum((a - b) ** 2 for a, b in zip(l1, l2))
A = sum(a ** 2 for a in l1)
B = sum(a * b for a, b in zip(l1, l2))
C = sum(b ** 2 for b in l2)
expanded = A - 2 * B + C

# ---------------------------------------------------------------------------
print("1. the expansion is exact")
_check("sum (l1 - l2)^2 == A - 2B + C", direct - expanded)

# ---------------------------------------------------------------------------
print("2. the self-distance is zero in exact arithmetic")
same = {b: a for a, b in zip(l1, l2)}
_check("A - 2B + C == 0 when l2 == l1", expanded.subs(same))
_check("B == A when l2 == l1, term by term",
       sum((a * b - a ** 2) ** 2 for a, b in zip(l1, l2)).subs(same))

# ---------------------------------------------------------------------------
# 3. Floating point.  Let a be the float that one accumulation method returns
#    for A.  For a self-pair the terms of B are the terms of A, so the same
#    method returns the same float a for B and for C.  Then:
#      fl(2 a)       = 2 a      a doubling only changes the exponent, unless
#                               2a overflows
#      fl(a - 2 a)   = -a       Sterbenz: y/2 <= x <= 2y makes x - y exact,
#                               and here x = a, y = 2a, so y/2 = x; -a does not
#                               underflow, since a is a sum of squared lengths
#                               well inside the float64 range
#      fl(-a + a)    = 0        a number minus itself is exactly zero
#    Each step below is the exact value the rounded step returns.
print("3. one accumulation method gives exactly zero in floating point")
a = sp.Symbol("a", positive=True)
x, y = a, 2 * a
_check("Sterbenz holds for x = a, y = 2a: x - y/2 >= 0", sp.Min(x - y / 2, 0))
_check("Sterbenz holds for x = a, y = 2a: 2y - x >= 0", sp.Min(2 * y - x, 0))
step1 = 2 * a
step2 = a - step1
step3 = step2 + a
_check("(a - 2a) + a == 0", step3)

# ---------------------------------------------------------------------------
print("4. a tolerance relative to A + C does not depend on the scale")
k, tau = sp.symbols("k tau", positive=True)
scaled = {v: k * v for v in l1 + l2}
lhs = expanded
rhs = tau * (A + C)
# The comparison d^2 <= tau (A + C) is unchanged when every length is scaled by
# k: both sides gain the same factor k^2.
_check("d^2 scales by k^2", sp.expand(lhs.subs(scaled, simultaneous=True) - k**2 * lhs))
_check("tau (A + C) scales by k^2",
       sp.expand(rhs.subs(scaled, simultaneous=True) - k**2 * rhs))

print("\nAll checks passed.")
