"""How the batch size of a quality-diversity search can change its QD-score curve,
and what each form does to the growth exponent and the halt.

Q(v) is the QD-score after v variations, and beta(v) = d ln Q / d ln v is its
growth exponent, the elasticity that the QD-score halt compares with tau.  The
batch size M is the number of variations made from one snapshot of the
archive.  Two forms for its effect are compared.  Neither is derived from a
mechanism here; they are the two limiting hypotheses.

1. Lag.  A batch costs a fixed number of variations, c = c(M) > 0:
   Q_c(v) = Q(v - c).
2. Effort scale.  A batch divides the effective effort, s = s(M) >= 1:
   Q_s(v) = Q(v / s).  This is the form for a search whose progress is set by
   the number of sequential generations, v / M, rather than by v.

c and s are free symbols: the theory does not fix them.  The script checks:

1. Under the effort scale, beta_s(v) = beta(v / s) for any Q.  So when beta
   falls through tau once, at v*, the scaled search reaches tau at s v*: the
   variations to halt are multiplied by s, whatever tau is.
2. Under the lag, beta_c(v) = v / (v - c) * beta(v - c).  For the Clench
   function (Soberon and Llorente 1993), the variations to halt exceed v* by
   an amount whose ratio to v* goes to 0 as tau goes to 0.  The lag is
   absorbed by a long survey.
3. The ratio Q_s(v) / Q(v) at large v depends on whether Q saturates.  For a
   saturating function (Clench, the negative exponential) it goes to 1: every
   batch size reaches the same ceiling, which is the regime of a fixed, small
   archive.  For a power law, Q = A v^b with 0 < b < 1, which does not
   saturate, it is s^(-b) at every v: the cost of the batch never vanishes.
   The lag ratio Q_c(v) / Q(v) goes to 1 in both cases.

No measured number enters.
"""
import sympy as sp

v, s, c, a, b, tau, A = sp.symbols("v s c a b tau A", positive=True)
u = sp.symbols("u", positive=True)
Q = sp.Function("Q")


def beta_of(q):
    """The growth exponent v d ln q / d ln v."""
    return sp.simplify(v * sp.diff(sp.log(q), v))


# 1. Effort scale, for any Q: beta_s(v) = beta(v / s).
beta_generic = (u * sp.diff(Q(u), u) / Q(u))
beta_scaled = beta_of(Q(v / s))
assert sp.simplify(beta_scaled - beta_generic.subs(u, v / s).doit()) == 0
print("1. effort scale: beta_s(v) = beta(v/s) for any Q                     ok")

# The variations to halt scale by s.  Clench: Q = a v / (1 + b v),
# beta = 1 / (1 + b v), and beta = tau at v* = (1/tau - 1) / b.
clench = a * v / (1 + b * v)
v_star = sp.solve(sp.Eq(beta_of(clench), tau), v)
assert len(v_star) == 1
v_star = v_star[0]
v_star_s = sp.solve(sp.Eq(beta_of(clench.subs(v, v / s)), tau), v)
assert len(v_star_s) == 1
assert sp.simplify(v_star_s[0] / v_star - s) == 0
# Negative exponential: the halt has no closed form, but beta_s(v) = beta(v/s)
# holds for it as for any Q, so its halt scales by s as well.
negexp = a * (1 - sp.exp(-b * v))
assert sp.simplify(beta_of(negexp.subs(v, v / s))
                   - beta_of(negexp).subs(v, v / s)) == 0
print("   variations to halt are multiplied by s (Clench, negative exp.)   ok")

# 2. Lag: beta_c(v) = v / (v - c) * beta(v - c), for any Q.
beta_lag = beta_of(Q(v - c))
assert sp.simplify(beta_lag - v / (v - c) * beta_generic.subs(u, v - c).doit()) == 0
# Clench under the lag: beta_c(v) = tau has one root above c.  The threshold
# is written tau = 1 / (1 + t) with t > 0, which states 0 < tau < 1, and
# tau -> 0 is t -> oo.  Then v* = t / b.
t = sp.symbols("t", positive=True)
tau_t = 1 / (1 + t)
v_star_t = sp.simplify(v_star.subs(tau, tau_t))
assert sp.simplify(v_star_t - t / b) == 0
lagged = sp.simplify(beta_of(clench.subs(v, v - c)))
roots = sp.solve(sp.Eq(lagged, tau_t), v)
assert len(roots) == 2
# The root above c is the one that reduces to v* when c = 0.
v_lag = [r for r in roots if sp.simplify(r.subs(c, 0) - v_star_t) == 0]
assert len(v_lag) == 1
v_lag = v_lag[0]
# v_lag - c = (t + sqrt(t^2 + 4 b c (1 + t))) / (2 b), a sum of positive
# terms over a positive one.  The other root is below c, outside the domain.
assert sp.simplify(v_lag - c - (t + sp.sqrt(t**2 + 4 * b * c * (1 + t))) / (2 * b)) == 0
assert sp.simplify(v_lag - c).is_positive is True
excess = sp.simplify((v_lag - v_star_t) / v_star_t)
assert sp.limit(excess, t, sp.oo) == 0
print("2. lag: beta_c(v) = v/(v-c) beta(v-c); halt excess / v* -> 0 as tau->0 ok")

# 3. The ratio of the curves at large v.
assert sp.limit(clench.subs(v, v / s) / clench, v, sp.oo) == 1
assert sp.limit(negexp.subs(v, v / s) / negexp, v, sp.oo) == 1
power = A * v**b
assert sp.simplify(power.subs(v, v / s) / power - s**(-b)) == 0
assert sp.limit(clench.subs(v, v - c) / clench, v, sp.oo) == 1
assert sp.limit(power.subs(v, v - c) / power, v, sp.oo) == 1
# A pure power law has a constant exponent, so the halt does not separate the
# two forms for it: beta = b everywhere, with or without the batch.
assert beta_of(power) == b and sp.simplify(beta_of(power.subs(v, v / s)) - b) == 0
print("3. Q_s/Q -> 1 if Q saturates; = s^(-b) for a power law; Q_c/Q -> 1  ok")
