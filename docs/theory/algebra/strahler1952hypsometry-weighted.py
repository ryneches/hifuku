"""Weighted hypsometric volume and band identities used by the halt evaluation.

An archive holds n elites with log-likelihoods l_1 >= ... >= l_n, and each
elite carries a weight w_k >= 0.  The weighted hypsometric curve is

    a_w(L) = sum of w_k over the elites with l_k >= L.

With every weight 1 it is the curve a(L) = #{k : l_k >= L} of
``strahler1952hypsometry-band.py``.  Three identities are used.

1. The weighted volume above a floor F, by Strahler's slab construction (his
   Equation I and Figure 3).  The curve a_w(L) is W_k = w_1 + ... + w_k on the
   interval (l_(k+1), l_k], with l_(n+1) = F.  Slab k has area W_k and
   thickness l_k - l_(k+1).  The sum of the slabs equals the sum of
   w_k (l_k - F).
2. The weighted band.  For a later archive m_1 >= ... >= m_N with weights
   v_j and total weight V, the condition

       a'_w(L) <= a_w(L - eps) + alpha V   for every L

   holds exactly when every later elite j satisfies m_j - eps <= T(c_j).
   Here c_j = a'_w(m_j) - alpha V is the weighted count that the earlier
   curve must reach at m_j - eps.  T(c) is the highest elevation at which
   the earlier curve reaches c.  A later elite with c_j <= 0 asks nothing.
   No elevation reaches a c_j above the earlier total weight, and then no eps
   satisfies the condition.  The smallest eps >= 0 that satisfies the
   condition is therefore the largest of 0 and the values m_j - T(c_j).
3. With every weight 1, this smallest eps equals the rank form with
   K = floor(alpha N): an integer count c satisfies c <= x + alpha N exactly
   when c <= x + floor(alpha N), for an integer x.

Identity 1 is checked on symbols.  Identities 2 and 3 are statements about
order, so they are checked exhaustively on small integer archives, with
weights and alpha among small rationals.  No measured number enters.  The
quantities eps, alpha, F and the weights are free: the theory does not fix
them.
"""
import itertools
from fractions import Fraction

import sympy as sp

# 1. Weighted volume, by Strahler's slab construction.  Slab k has area
#    W_k = w_1 + ... + w_k, the weighted count of the elites at or above the
#    interval (l_(k+1), l_k], and thickness l_k - l_(k+1).
F = sp.Symbol("F", real=True)
for n in range(1, 7):
    levels = list(sp.symbols(f"l1:{n + 1}", real=True)) + [F]
    weights = list(sp.symbols(f"w1:{n + 1}", nonnegative=True))
    cumulative = [sum(weights[:k + 1]) for k in range(n)]
    slabs = sum(cumulative[k] * (levels[k] - levels[k + 1]) for k in range(n))
    elites = sum(w * (level - F) for w, level in zip(weights, levels[:n]))
    assert sp.expand(slabs - elites) == 0
print("1. weighted slab sum = sum of w (l - F), n = 1..6, symbolic weights  ok")


# 2. Weighted band.  The curve form is checked at every elevation where either
#    side can change, and the smallest eps is searched among the differences
#    that can bound it.

def curve(archive, x):
    """a_w(x) for an archive of (value, weight) pairs."""
    return sum(w for v, w in archive if v >= x)


def band_holds(now, then, eps, alpha):
    total = sum(w for _v, w in now)
    grid = {v for v, _w in now} | {v + eps for v, _w in then} | \
        {v for v, _w in then}
    return all(curve(now, x) <= curve(then, x - eps) + alpha * total
               for x in grid)


def smallest_eps_by_curve(now, then, alpha):
    """The smallest eps >= 0 for which the curve form holds, or None."""
    candidates = sorted({Fraction(0)} | {Fraction(m - l) for m, _v in now
                                         for l, _w in then if m - l > 0})
    for eps in candidates:
        if band_holds(now, then, eps, alpha):
            return eps
    return None


def highest_reaching(then, c):
    """T(c): the highest elevation at which the earlier curve reaches c."""
    reaching = [l for l, _w in then if curve(then, l) >= c]
    return max(reaching) if reaching else None


def smallest_eps_by_elites(now, then, alpha):
    """The largest of 0 and m_j - T(c_j) over the later elites, or None."""
    total = sum(w for _v, w in now)
    eps = Fraction(0)
    for m, _v in now:
        c = curve(now, m) - alpha * total
        if c <= 0:
            continue
        t = highest_reaching(then, c)
        if t is None:
            return None
        eps = max(eps, Fraction(m - t))
    return eps


VALUES = range(3)
WEIGHTS = (Fraction(0), Fraction(1, 2), Fraction(1))
ALPHAS = (Fraction(0), Fraction(1, 4), Fraction(1, 2))


def archives(max_size):
    for n in range(max_size + 1):
        for values in itertools.product(VALUES, repeat=n):
            for weights in itertools.product(WEIGHTS, repeat=n):
                yield tuple(zip(values, weights))


cases = 0
for then in archives(2):
    for now in archives(3):
        for alpha in ALPHAS:
            assert smallest_eps_by_curve(now, then, alpha) == \
                smallest_eps_by_elites(now, then, alpha)
            cases += 1
print(f"2. curve form == maximum over later elites, {cases} cases           ok")


# 3. Unit weights recover the rank form with K = floor(alpha N).

def rank_form(now_values, then_values, alpha):
    now = sorted(now_values, reverse=True)
    then = sorted(then_values, reverse=True)
    k = int(alpha * len(now))            # floor, for alpha >= 0
    if len(now) - k > len(then):
        return None
    return max([Fraction(0)] + [Fraction(now[r] - then[r - k])
                                for r in range(k, len(now))])


cases = 0
for n_then in range(4):
    for n_now in range(5):
        for then_values in itertools.product(range(4), repeat=n_then):
            for now_values in itertools.product(range(4), repeat=n_now):
                for alpha in ALPHAS + (Fraction(1, 3), Fraction(3, 4)):
                    now = tuple((v, Fraction(1)) for v in now_values)
                    then = tuple((v, Fraction(1)) for v in then_values)
                    assert smallest_eps_by_elites(now, then, alpha) == \
                        rank_form(now_values, then_values, alpha)
                    cases += 1
print(f"3. unit weights == rank form with K = floor(alpha N), {cases} cases ok")
