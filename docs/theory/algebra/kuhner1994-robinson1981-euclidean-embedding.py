"""Verify that the CBS+RF tree metric is squared-Euclidean by construction.

The metric (hifuku.metric.branch_score) is

    d^2 = (1 - w) * CBS^2 / c_ref + w * RF / r_ref,    w in [0, 1], c_ref, r_ref > 0.

Sources: kuhner1994branch (branch score), robinson1981rf (RF distance).

Both terms are squared Euclidean distances, and a non-negative combination of
squared Euclidean distances is squared Euclidean.  Therefore d^2 is of negative
type for ANY set of trees: classical MDS of d has no negative eigenvalues, always.
An observed zero negative-eigenvalue mass confirms the metric, it is not a property
of the data.  The three identities below establish this.
"""
import sympy as sp

n = 4  # a small number of splits; the identities hold for any n

# 1. Branch score: CBS^2 = A - 2B + C = sum_s (l_is - l_js)^2, with A = sum l_i^2,
#    C = sum l_j^2, B = sum l_i l_j over the shared splits (absent splits have
#    length 0, so they contribute nothing).  Squared Euclidean on branch lengths.
li = sp.symbols("l0:%d" % n)
lj = sp.symbols("m0:%d" % n)
A = sum(x ** 2 for x in li)
C = sum(x ** 2 for x in lj)
B = sum(a * b for a, b in zip(li, lj))
cbs_sq = A - 2 * B + C
assert sp.simplify(cbs_sq - sum((a - b) ** 2 for a, b in zip(li, lj))) == 0

# 2. Robinson-Foulds: RF = |S_i| + |S_j| - 2|S_i ∩ S_j| = sum_s (x_is - x_js)^2 for
#    binary split indicators x in {0, 1}.  Hamming distance on binary vectors is
#    squared Euclidean because |x - y| = (x - y)^2 when x, y in {0, 1}.
xi = sp.symbols("x0:%d" % n)
xj = sp.symbols("y0:%d" % n)
rf = sum(xi) + sum(xj) - 2 * sum(a * b for a, b in zip(xi, xj))
hamming = sum((a - b) ** 2 for a, b in zip(xi, xj))
binary = {**{a ** 2: a for a in xi}, **{b ** 2: b for b in xj}}   # x^2 = x on {0,1}
assert sp.simplify(sp.expand(hamming).xreplace(binary) - rf) == 0

# 3. Non-negative combination of squared Euclidean distances is squared Euclidean:
#    a||u_i - u_j||^2 + b||v_i - v_j||^2 = ||w_i - w_j||^2 with
#    w = concat(sqrt(a) u, sqrt(b) v).  One coordinate per space suffices.
a, b = sp.symbols("a b", nonnegative=True)
u_i, u_j, v_i, v_j = sp.symbols("u_i u_j v_i v_j")
lhs = a * (u_i - u_j) ** 2 + b * (v_i - v_j) ** 2
rhs = (sp.sqrt(a) * u_i - sp.sqrt(a) * u_j) ** 2 + (sp.sqrt(b) * v_i - sp.sqrt(b) * v_j) ** 2
assert sp.simplify(lhs - rhs) == 0

print("verified: CBS^2 and RF are each squared Euclidean, and their non-negative")
print("combination d^2 is squared Euclidean; the metric is flat by construction.")
