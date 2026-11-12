"""Weighted shift between two hypsometric curves, used by the halt evaluation.

Plot an archive's hypsometric curve as log-likelihood against the number of
niches at or above it: the elite at position x = 1 is the best, and the curve
falls to the floor at x = N.  As a survey runs, its curve moves up, as elites
improve, and to the right, as niches fill.  The halt rule compares the curve
at v, l'(x) for x = 1..N', with an earlier curve l(x), x = 1..N.  Both are
read above the current floor F: an earlier value below F counts as F, and
past its last niche the earlier curve is F.

Each position x of the later curve carries a weight w_x >= 0.  The shift at x
is multiplied by its weight before the shifts are combined.

1. Weighted area.  A_w = sum over x of w_x (l'(x) - l(x)).  With unit
   weights it equals V'(F) - V(F), the gain in the volume above F, which is
   the area between the two curves by Strahler's slab construction (his
   Equation I; see ``strahler1952hypsometry-band.py``).
2. Weighted band.  The rightward shift is the sum of w_x over the later
   positions past the earlier curve's end.  The band is infinite when it
   exceeds alpha N'.  Otherwise it is the largest of 0 and the weighted rise
   w_r (l'(r) - l(r - K)) over r > K, with K = floor(alpha N').  With unit
   weights this is the present band distance.  The rightward shift N' - N
   exceeds alpha N' exactly when it exceeds K, because N' - N is a whole
   number.  When it does not, no rank past N + K remains.
3. Lowering a weight never raises the weighted band, and never makes a finite
   band infinite.  So a user who lowers a weight makes the band condition
   easier to meet, never harder.

Identity 1 is checked on symbols.  Identities 2 and 3 are statements about
order, so they are checked exhaustively on small integer archives, with
weights and alpha among small rationals.  No measured number enters.  The
quantities alpha, F and the weights are free: the theory does not fix them.
"""
import itertools
from fractions import Fraction

import sympy as sp

# 1. With unit weights, the shift sum is the volume gain above F.  Past the
#    end of either curve, the curve is F.
F = sp.Symbol("F", real=True)
for n_then in range(0, 5):
    for n_now in range(0, 5):
        later = list(sp.symbols(f"m1:{n_now + 1}", real=True))
        earlier = list(sp.symbols(f"l1:{n_then + 1}", real=True))
        span = max(n_now, n_then)
        at = lambda curve, x: curve[x] if x < len(curve) else F
        shifts = sum(at(later, x) - at(earlier, x) for x in range(span))
        gain = sum(m - F for m in later) - sum(l - F for l in earlier)
        assert sp.expand(shifts - gain) == 0
print("1. unit-weight shift sum = volume gain above F, sizes 0..4       ok")


def weighted_band(now, then, weights, alpha, floor):
    """The weighted band of two best-first value lists, or None if infinite."""
    n_now, n_then = len(now), len(then)
    rightward = sum(weights[x] for x in range(n_then, n_now))
    if rightward > alpha * n_now:
        return None
    k = int(alpha * n_now)               # floor, for alpha >= 0
    rises = [weights[r] * (now[r] - (then[r - k] if r - k < n_then
                                      else floor))
             for r in range(k, n_now)]
    return max([Fraction(0)] + rises)


def rank_form(now, then, alpha):
    """The present band distance of two best-first value lists, or None."""
    k = int(alpha * len(now))
    if len(now) - k > len(then):
        return None
    return max([Fraction(0)] + [Fraction(now[r] - then[r - k])
                                for r in range(k, len(now))])


def best_first(values):
    return tuple(sorted(values, reverse=True))


ALPHAS = (Fraction(0), Fraction(1, 4), Fraction(1, 3), Fraction(1, 2),
          Fraction(3, 4))

# 2. Unit weights recover the present band distance.
cases = 0
for n_then in range(4):
    for n_now in range(5):
        for then in itertools.product(range(4), repeat=n_then):
            for now in itertools.product(range(4), repeat=n_now):
                now_s, then_s = best_first(now), best_first(then)
                unit = [Fraction(1)] * n_now
                for alpha in ALPHAS:
                    assert weighted_band(now_s, then_s, unit, alpha, 0) == \
                        rank_form(now_s, then_s, alpha)
                    cases += 1
print(f"2. unit weights == present band distance, {cases} cases          ok")

# 3. Lowering one weight never raises the band and never makes it infinite.
WEIGHTS = (Fraction(0), Fraction(1, 2), Fraction(1))
cases = 0
for n_then in range(3):
    for n_now in range(4):
        for then in itertools.product(range(3), repeat=n_then):
            for now in itertools.product(range(3), repeat=n_now):
                now_s, then_s = best_first(now), best_first(then)
                for weights in itertools.product(WEIGHTS, repeat=n_now):
                    for alpha in ALPHAS:
                        before = weighted_band(now_s, then_s, weights, alpha, 0)
                        for x in range(n_now):
                            for lower in WEIGHTS:
                                if lower >= weights[x]:
                                    continue
                                changed = list(weights)
                                changed[x] = lower
                                after = weighted_band(now_s, then_s, changed,
                                                      alpha, 0)
                                if before is not None:
                                    assert after is not None and after <= before
                                cases += 1
print(f"3. lowering a weight never raises the band, {cases} cases        ok")
