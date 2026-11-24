"""Verify that the branch score of a tree with itself is zero.

The squared branch score over merged split-length vectors is an L2 distance:

    d^2 = sum_K (l1[K] - l2[K])^2

The implementation expands it, because the device keeps A and B per node and
updates them in O(1) per move rather than rescanning the splits:

    d^2 = A - 2B + C,   A = sum l1^2,  B = sum l1 l2,  C = sum l2^2

The two forms are equal in exact arithmetic, so d(t, t) = 0.  This script
checks that, then checks why the implementation did not deliver it and what
does.

The cause was not the cancellation the expansion invites.  A, B and C were
summed by two different methods.  A and C used ``sum``, which since CPython
3.12 compensates its rounding for floats, and B used a plain ``+=`` loop, which
does not.  Given the same terms in the same order the two disagree by the
compensation, so A - 2B + C read about 1e-13 instead of zero even though every
term of B equalled the matching term of A.  Summing B the same way makes the
self-distance exactly zero at every size tried.

Ref: kuhner1994branch (branch score).
Ref: higham2002accuracy (section 4.3, p. 85, eq. 4.10: compensated summation
with the corrections accumulated separately, the variant of Kielbasinski and
of Neumaier that CPython uses, and its error bound).  The implementation is in
metric/branch_score.py.
"""
import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# 1. The expanded form equals the direct form, so the expansion is exact.

n = 6
l1 = sp.symbols(f"l1_0:{n}", positive=True)
l2 = sp.symbols(f"l2_0:{n}", positive=True)

direct = sum((a - b) ** 2 for a, b in zip(l1, l2))
A = sum(a ** 2 for a in l1)
B = sum(a * b for a, b in zip(l1, l2))
C = sum(b ** 2 for b in l2)
expanded = A - 2 * B + C

assert sp.simplify(direct - expanded) == 0
print("1. sum (l1 - l2)^2 == A - 2B + C                      ok")

# ---------------------------------------------------------------------------
# 2. The self-distance is exactly zero in exact arithmetic.

same = {b: a for a, b in zip(l1, l2)}
assert sp.simplify(expanded.subs(same)) == 0
assert sp.simplify(direct.subs(same)) == 0
print("2. d(t, t)^2 == 0 in exact arithmetic                  ok")

# ---------------------------------------------------------------------------
# 3. In floating point the answer depends on how each sum is accumulated.
#
# For a self-pair every term of B equals the matching term of A, so any single
# consistent method gives A == B == C and then A - 2B + C is exactly zero:
# 2 * A is exact, A - 2A is exactly -A, and -A + A is exactly zero.

rng = np.random.default_rng(0)

print()
print("3. self-distance by accumulation method")
print("   %8s %6s %16s %16s" % ("splits", "scale", "mixed", "consistent"))

worst_mixed = 0.0
for n_splits in (16, 64, 125, 512, 2048):
    for scale in (0.1, 1.0, 10.0):
        lengths = rng.uniform(0.01, scale, n_splits).tolist()

        # A and C compensated, B naive: the state before the fix.
        A_f = sum(v * v for v in lengths)
        C_f = A_f
        B_naive = 0.0
        for v in lengths:
            B_naive += v * v
        mixed = A_f - 2.0 * B_naive + C_f

        # All three compensated: the state after it.
        B_sum = sum(v * v for v in lengths)
        consistent = A_f - 2.0 * B_sum + C_f

        worst_mixed = max(worst_mixed, abs(mixed))
        assert consistent == 0.0, "a consistent accumulation must give exact zero"
        print("   %8d %6.1f %16.3e %16.3e"
              % (n_splits, scale, mixed, consistent))

print()
print("   worst mixed residual   = %.3e" % worst_mixed)
print("   consistent residual    = 0 at every size and scale")
print("   compensated sum matches the naive loop only when they agree by luck")

# ---------------------------------------------------------------------------
# 4. The snap is the second line of defense, for the device.
#
# The device cannot compensate: it maintains A and B incrementally in its own
# accumulators across moves, so its residual is a genuine cancellation error
# proportional to the magnitude of the terms rather than to the answer.  A
# tolerance there is therefore a fraction of (A + C), which is scale free.

eps = np.finfo(np.float64).eps
SNAP = 1e-14
print()
print("4. the device tolerance is relative, not absolute")
print("   float64 eps        = %.3e" % eps)
print("   _BRANCH_SCORE_SNAP = %.1e, which is %.0f eps" % (SNAP, SNAP / eps))
print("   one standard deviation of a branch slide sits at 2.5e-07 of (A + C),")
print("   so the tolerance is %.0e below the smallest move the walk makes."
      % (2.5e-07 / SNAP))
assert SNAP > 8 * eps, "the tolerance must clear the rounding floor"
assert SNAP < 2.5e-07 / 1e6, "the tolerance must stay far below a real move"
print("   both bounds hold                                    ok")
