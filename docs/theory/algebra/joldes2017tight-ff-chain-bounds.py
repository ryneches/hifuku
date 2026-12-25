"""Derive the error bounds of a chain of float-float additions and of a chain
of float-float multiplications, from the error bound of one operation.

Each float-float operation returns its exact result times (1 + delta), with
|delta| <= eps, where eps is the relative error bound of that operation:
3u^2 / (1 - 4u) for ff_add (joldes2017tight, Theorem 3.1) and
11u^2 / (2 (1 + u)^2) for ff_mul (muller2022formalization, Theorem 2.7, the
larger of the bounds for DWTimesDW1 and DWTimesDW2).  eps is a free symbol
here: its value is taken from the sources, not derived.

Sum chain.  S_0 = 0, S_k = ff_add(S_{k-1}, x_k), and S*_k = x_1 + ... + x_k
exactly.  With T_k = S_{k-1} + x_k, the exact sum of the computed partial sum
and the next term, S_k = T_k (1 + delta_k).  The error E_k = S_k - S*_k obeys

    E_k = E_{k-1} + delta_k T_k,    |T_k| <= |S*_k| + |E_{k-1}|,

so |E_k| <= B_k, where B_0 = 0 and B_k = (1 + eps) B_{k-1} + eps |S*_k|.  The
closed form is

    B_K = eps * sum_{k=1..K} (1 + eps)^(K - k) |S*_k|
        <= eps * (1 + eps)^K * sum_{k=1..K} |S*_k|,

which is the bound the tests use.

Product chain.  P_0 = 1, P_k = ff_renorm(ff_mul(P_{k-1}, x_k)).  ff_renorm
scales by a power of two and adds no error while the low part stays normal,
so P_k = P_{k-1} x_k (1 + delta_k), and the relative error of P_K is
prod (1 + delta_k) - 1, bounded by (1 + eps)^K - 1.

No measured number enters.  The recurrence is checked symbolically for
chains of one to eight operations.

Ref: joldes2017tight (Theorem 3.1); muller2022formalization (Theorems 2.7
and 2.8).
Implemented in tests/test_wgsl_ff_bounds.py with the values
hifuku.precision.FF_ADD_RELATIVE_ERROR and FF_MUL_RELATIVE_ERROR, which
compute the two closed forms above from the float32 unit roundoff.
"""
import sympy as sp

eps = sp.symbols("eps", positive=True)
MAX_TERMS = 8
prefix = sp.symbols(f"s1:{MAX_TERMS + 1}", nonnegative=True)   # |S*_k|


def closed_form(K):
    return eps * sum((1 + eps) ** (K - k) * prefix[k - 1] for k in range(1, K + 1))


# The closed form satisfies the recurrence B_k = (1 + eps) B_{k-1} + eps |S*_k|.
previous = sp.Integer(0)
for K in range(1, MAX_TERMS + 1):
    recurrence = (1 + eps) * previous + eps * prefix[K - 1]
    assert sp.expand(closed_form(K) - recurrence) == 0, K
    previous = closed_form(K)

# The closed form is at most eps (1 + eps)^K times the sum of the |S*_k|: each
# coefficient (1 + eps)^(K - k) is at most (1 + eps)^K, since eps > 0.
for K in range(1, MAX_TERMS + 1):
    gap = eps * (1 + eps) ** K * sum(prefix[:K]) - closed_form(K)
    for k in range(1, K + 1):
        coefficient = sp.expand(gap).coeff(prefix[k - 1])
        assert sp.simplify(coefficient - eps * ((1 + eps) ** K - (1 + eps) ** (K - k))) == 0
        assert ((1 + eps) ** K - (1 + eps) ** (K - k)).subs(eps, sp.Rational(1, 10)) >= 0

# Product chain: the relative error of the product of K factors, each with
# relative error delta_k, is prod (1 + delta_k) - 1.  For |delta_k| <= eps,
# |prod (1 + delta_k) - 1| <= prod (1 + |delta_k|) - 1 <= (1 + eps)^K - 1,
# because expanding the product gives a sum of monomials in the delta_k, each
# bounded by the same monomial in |delta_k| (higham2002accuracy, Lemma 3.1).
# The second inequality is attained at delta_k = eps, which the check below
# confirms.
deltas = sp.symbols(f"d1:{MAX_TERMS + 1}")
for K in range(1, MAX_TERMS + 1):
    relative = sp.prod([1 + d for d in deltas[:K]]) - 1
    extreme = relative.subs({d: eps for d in deltas[:K]})
    assert sp.simplify(extreme - ((1 + eps) ** K - 1)) == 0

print("sum chain:     |E_K| <= eps (1 + eps)^K sum_k |S*_k|")
print("product chain: relative error <= (1 + eps)^K - 1")
