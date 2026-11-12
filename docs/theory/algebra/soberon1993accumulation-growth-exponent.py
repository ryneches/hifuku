"""Growth exponent of three accumulation functions, for the QD-score halt.

For a quantity Q(v) that grows with effort v, the growth exponent is the
elasticity beta(v) = d ln Q / d ln v: a doubling of effort multiplies Q by
about 2**beta.  The three accumulation functions of Soberon and Llorente
(1993) are checked here:

1. negative exponential, Q = a (1 - exp(-b v));
2. Clench (Michaelis-Menten), Q = a v / (1 + b v);
3. logarithmic, Q = ln(1 + z a v) / z.

For each function, the script checks the closed form of beta.  It also checks
that beta falls from 1 toward 0 as v grows, so that beta = tau has one
solution for 0 < tau < 1.  For the Clench function, the script gives that
solution in closed form.  The parameters a, b, z and the threshold tau are
free symbols: the theory does not fix them.  No measured number enters.
"""
import sympy as sp

v, a, b, z, tau = sp.symbols("v a b z tau", positive=True)
x, u = sp.symbols("x u", positive=True)


def beta_of(q):
    return sp.simplify(sp.diff(sp.log(q), v) * v)


# 1. Negative exponential: beta = x / (exp(x) - 1) with x = b v.
q_exp = a * (1 - sp.exp(-b * v))
beta_exp = beta_of(q_exp)
assert sp.simplify(beta_exp - (b * v) / (sp.exp(b * v) - 1)) == 0
g = x / (sp.exp(x) - 1)
assert sp.limit(g, x, 0) == 1 and sp.limit(g, x, sp.oo) == 0
# g'(x) < 0 for x > 0: the numerator of g' is e^x (1 - x) - 1 < 0.
num = sp.simplify(sp.diff(g, x) * (sp.exp(x) - 1) ** 2)
assert sp.simplify(num - (sp.exp(x) * (1 - x) - 1)) == 0
h = sp.exp(x) * (1 - x) - 1
assert h.subs(x, 0) == 0 and sp.simplify(sp.diff(h, x) + x * sp.exp(x)) == 0
print("1. negative exponential: beta = x/(e^x - 1), x = b v, falls 1 -> 0   ok")

# 2. Clench: beta = 1 / (1 + b v); beta = tau at v = (1/tau - 1) / b.
q_cl = a * v / (1 + b * v)
beta_cl = beta_of(q_cl)
assert sp.simplify(beta_cl - 1 / (1 + b * v)) == 0
v_tau = sp.solve(sp.Eq(beta_cl, tau), v)
assert len(v_tau) == 1 and sp.simplify(v_tau[0] - (1 / tau - 1) / b) == 0
print("2. Clench: beta = 1/(1 + b v), v_tau = (1/tau - 1)/b                ok")

# 3. Logarithmic: beta = u / ((1 + u) ln(1 + u)) with u = z a v.
q_lg = sp.log(1 + z * a * v) / z
beta_lg = beta_of(q_lg)
k = u / ((1 + u) * sp.log(1 + u))
assert sp.simplify(beta_lg - k.subs(u, z * a * v)) == 0
assert sp.limit(k, u, 0) == 1 and sp.limit(k, u, sp.oo) == 0
# k'(u) < 0 for u > 0: the numerator of k' is ln(1+u) - u < 0.
numk = sp.simplify(sp.diff(k, u) * ((1 + u) * sp.log(1 + u)) ** 2)
assert sp.simplify(numk - (sp.log(1 + u) - u)) == 0
print("3. logarithmic: beta = u/((1+u) ln(1+u)), u = z a v, falls 1 -> 0    ok")
