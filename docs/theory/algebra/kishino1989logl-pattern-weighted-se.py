"""Kishino and Hasegawa's standard error over site patterns with weights.

Kishino and Hasegawa (1989, eq. 12) estimate the variance of the difference of
two trees' log-likelihoods from the per-site differences d_h:

    Var = n / (n - 1) * sum_h (d_h - dbar)^2,    dbar = (1/n) sum_h d_h.

hifuku stores site patterns, each with a weight w_p, the number of sites that
show it, and n = sum_p w_p.  This script verifies that the same variance follows
from the patterns and weights, that the variance of a tree against itself is
zero, and that the per-site differences, and with them the statistic
z = sum_h d_h / sqrt(Var), do not change when both trees' site log-likelihoods
shift by a common amount at every site.

Ref: kishino1989logl (eq. 12).
"""
import sympy as sp


def _check(name, expr):
    simplified = sp.simplify(expr)
    assert simplified == 0, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


P = 3
d = sp.symbols("d0:%d" % P)
w = sp.symbols("w0:%d" % P, positive=True, integer=True)
n = sum(w)

print("1. The weighted form equals the form over expanded sites")
dbar_w = sum(wi * di for wi, di in zip(w, d)) / n
var_w = n / (n - 1) * sum(wi * (di - dbar_w) ** 2 for wi, di in zip(w, d))
# Expanded sites for the weights 2, 1, 3: pattern p repeated w_p times.
weights = {w[0]: 2, w[1]: 1, w[2]: 3}
sites = [d[0], d[0], d[1], d[2], d[2], d[2]]
m = len(sites)
dbar_s = sum(sites) / m
var_s = sp.Rational(m, m - 1) * sum((x - dbar_s) ** 2 for x in sites)
_check("eq. 12 over patterns == eq. 12 over sites", var_w.subs(weights) - var_s)
_check("the weighted mean == the mean over sites",
       dbar_w.subs(weights) - dbar_s)

print("2. A tree against itself has zero difference and zero variance")
zero = {di: 0 for di in d}
_check("Var with every d_h = 0", var_w.subs(zero))

print("3. A common shift of both trees leaves every d_h unchanged")
la = sp.symbols("a0:%d" % P)
lb = sp.symbols("b0:%d" % P)
c = sp.symbols("c0:%d" % P)
for k in range(P):
    _check(f"d_{k} under a common shift",
           ((la[k] + c[k]) - (lb[k] + c[k])) - (la[k] - lb[k]))
