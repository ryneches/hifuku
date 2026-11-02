"""Hypsometric band and volume identities used by the halt evaluation.

A survey archive holds n elites with log-likelihoods l_1 >= ... >= l_n.  Its
hypsometric curve is a(L) = #{k : l_k >= L}.  Two identities are used.

1. The volume above a floor F by slab construction (Strahler Equation I, Figure 3):
   the curve a(L) is k on the interval (l_(k+1), l_k], with l_(n+1) = F.  Slab k
   has area k and thickness l_k - l_(k+1).  The sum of slabs telescopes to the
   sum of (l_k - F).  An elite below F lies in no slab above F, so it adds nothing.
2. The one-sided band.  For a later archive m_1 >= ... >= m_N and a shift
   K = floor(alpha N), the condition
       a_m(L) <= a_l(L - eps) + K   for every L
   holds exactly when m_r - l_(r-K) <= eps for every rank r > K, with
   l_j = -inf for j > n.

Both are checked on symbols.  No measured number enters.  The quantities eps,
alpha and F are free: the theory does not fix them.
"""
import sympy as sp

# 1. Volume identity, by Strahler's slab construction (his Equation I and
#    Figure 3): the volume under a surface is the sum of horizontal slabs,
#    each the area above a level times its thickness.  For n elites sorted
#    l_1 >= ... >= l_n above a floor F, the curve a(L) is k on the interval
#    (l_(k+1), l_k], with l_(n+1) = F, so slab k has area k and thickness
#    l_k - l_(k+1).  The sum of the slabs telescopes to the sum of (l_k - F).
F = sp.Symbol("F", real=True)
for n in range(1, 7):
    levels = list(sp.symbols(f"l1:{n + 1}", real=True)) + [F]
    slabs = sum((k + 1) * (levels[k] - levels[k + 1]) for k in range(n))
    elites = sum(level - F for level in levels[:n])
    assert sp.expand(slabs - elites) == 0
print("1. sum of slabs = sum of (l - F) over elites above F, n = 1..6  ok")

# 2. Band identity, checked exhaustively on small integer archives.  The rank
#    form is a statement about order, so integer values of every relative
#    order cover it.
import itertools


def curve(vals, x):
    return sum(1 for v in vals if v >= x)


def band_holds(now, then, eps, k):
    grid = sorted(set(now) | {v + eps for v in then} | set(then))
    return all(curve(now, x) <= curve(then, x - eps) + k for x in grid)


def rank_holds(now, then, eps, k):
    now, then = sorted(now, reverse=True), sorted(then, reverse=True)
    for r in range(k, len(now)):
        j = r - k
        if j >= len(then) or now[r] - then[j] > eps:
            return False
    return True


for n_then in range(0, 4):
    for n_now in range(0, 4):
        for then in itertools.product(range(4), repeat=n_then):
            for now in itertools.product(range(4), repeat=n_now):
                for eps in range(3):
                    for k in range(3):
                        assert band_holds(now, then, eps, k) == \
                            rank_holds(now, then, eps, k)
print("2. band condition == rank condition, every small case           ok")
