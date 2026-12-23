"""How the number of sampled quartets must grow with the number of taxa.

A walker places a tree on a chart from N quartets drawn uniformly without
replacement from all Q = C(m, 4) quartets of m taxa.  This script derives
three sample-size rules and the dependence of their inputs on m.

  1. The mean of N of Q values drawn without replacement has variance
     sigma^2 (Q - N) / (N (Q - 1)), where sigma^2 is the variance of the Q
     values.
  2. A move that changes the terms of a share phi of the quartets moves a
     squared distance by a sample mean in which only the changed quartets are
     nonzero.  Its relative variance is (Q - N)/(N (Q - 1)) (1/phi_eff - 1),
     with phi_eff = phi/(1 + c^2) and c the coefficient of variation of the
     change over the changed quartets.  A relative precision eps needs
     N -> (1/phi_eff - 1)/eps^2 when Q is large.  To see the move at all with
     probability 1 - delta needs N >= ln(delta)/ln(1 - phi).
  3. The position error against the position on all quartets has standard
     deviation g sigma sqrt((Q - N)/(N (Q - 1))), with g a factor of the anchor
     triangle.  A cell of side h, resolved to h/z, needs
     N = Q B/(B + Q - 1) with B = (z g sigma/h)^2.  If h is fixed, N does not
     grow with m.  If h is a fixed multiple of a move's step, B grows as
     1/phi^2.
  4. An interchange across an edge with subtrees of a, b, c and e leaves, which
     exchanges the subtrees of b and c leaves, changes the type of a b c e
     quartets.  It also changes the central length of every quartet whose
     central path gains or loses the edge.  The two sets together hold
         S = C(a+b,2) C(c+e,2) + C(a+c,2) C(b+e,2)
             - 2 [C(a,2) C(e,2) + a b c e + C(b,2) C(c,2)] + a b c e
     quartets.  The smallest S over all splits of m is (m - 3)^2, at
     a = b = c = 1, so every interchange changes a share of at least about
     24/m^2.  On a complete balanced tree the interchange at an edge above a
     cherry changes 2 m^2 - 15 m + 29 quartets, a share near 48/m^2.  On a
     caterpillar, the interchange that keeps the larger pair of subtrees
     together changes (k - 1)(m - 3)(m - k - 1), a share near 24 u (1 - u)/m
     with u = k/m.  The other interchange at the same edge changes a share
     near 6 u^2 (1 - u)^2, which does not fall with m.
  5. A slide of the length of an internal edge changes the central length of
     C(a+b,2) C(c+e,2) quartets.  A slide of a pendant edge changes no central
     length.

phi_eff lies between the share of changed quartets that change type and the
share S/Q, depending on how large a change of length is against a change of
type.  With phi_eff between about 1/m^2 and a constant, rule 2 needs N of
order m^2 at most, and rule 3 with a cell tied to the step needs N of order
m^4 at most, which is a fixed share of Q.  The rule for a fixed cell does not
grow with m.  sigma, c, g and z are not fixed by the theory; they are free
symbols here.

The denominator s of the tree-scaled length, the mean total quartet length,
is a mean over the quartets of the sample, for each of the two trees
compared, so a sampled J_q is not a fixed value per quartet: it depends on
the sample through both trees' s.  To first order, the sampled d^2 is the
sample mean of a fixed value per quartet,
Y_q = J_q - beta_1 (t1_q / S1 - 1) - beta_2 (t2_q / S2 - 1), with t_q the
total length of the quartet tree, S_i tree i's mean of t_q over all quartets
and beta_i the mean over all quartets of x_iq dJ_q/dx_i
(lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py
section 5).  So rules 1 to 3 hold to first order with sigma the spread of Y in
place of J.  A move that changes any edge length also changes s, and so the
x of every quartet.  The share of that common change in a step is the R of
section 3 of the same script.  The counts of rules 4 and 5 do not include
it.

Ref: horvitz1952generalization (p. 671: estimator and sampling variance under
simple random sampling without replacement, from formulas (6) and (8)).
Ref: estabrook1985comparison (quartet types; the quartets an interchange changes).
The count a b c e of quartets that change type and the bound (1 - K/Q)^N are
derived in estabrook1985comparison-quartet-chart-placement.py.
"""
import itertools

import sympy as sp

# ---------------------------------------------------------------------------
# 1. Variance of the mean of a sample drawn without replacement.
#
# Horvitz and Thompson (p. 671) give, for simple random sampling of n of N
# elements, V(T) = N (N - n)/(n (N - 1)) sum_i (X_i - T/N)^2 for the estimated
# total T.  Divided by N^2, the estimated mean has variance
#     sigma^2 (Q - N)/(N (Q - 1)),   sigma^2 = (1/Q) sum_i (X_i - Xbar)^2,
# in the notation here (Q elements, N drawn).  Check by enumeration of every
# sample of a small population with symbolic values.
Qs, Ns = 6, 3
X = sp.symbols(f"x0:{Qs}")
xbar = sum(X) / Qs
sigma2 = sum((xi - xbar) ** 2 for xi in X) / Qs
samples = list(itertools.combinations(range(Qs), Ns))
var_mean = sum((sum(X[i] for i in s) / Ns - xbar) ** 2 for s in samples) / len(samples)
assert sp.expand(var_mean - sigma2 * sp.Rational(Qs - Ns, Ns * (Qs - 1))) == 0
print("1. Var(mean of N of Q, without replacement) = sigma^2 (Q-N)/(N (Q-1))  [OK]")

# ---------------------------------------------------------------------------
# 2. The step of one move on a fixed sample.
#
# On a fixed sample, the change of a squared distance under one move is the
# mean over the sample of delta_q = J_q(T', A) - J_q(T, A).  delta_q = 0 off
# the K changed quartets.  Over the changed ones, let delta have mean mu and
# variance v, so c^2 = v/mu^2.  Over all Q quartets:
#     mean = phi mu,   variance = phi (v + mu^2) - (phi mu)^2.
phi, mu, v, c, eps, delta = sp.symbols("phi mu v c epsilon delta", positive=True)
Q, N = sp.symbols("Q N", positive=True)
pop_mean = phi * mu
pop_var = phi * (v + mu ** 2) - pop_mean ** 2

# Check the population moments on a population of Q values, K equal to
# symbolic changed values and the rest zero.
Kc, Qc = 3, 8
d = sp.symbols(f"d0:{Kc}")
vals = list(d) + [0] * (Qc - Kc)
m1 = sum(vals) / Qc
m2 = sum(t ** 2 for t in vals) / Qc - m1 ** 2
mu_c = sum(d) / Kc
v_c = sum((t - mu_c) ** 2 for t in d) / Kc
phi_c = sp.Rational(Kc, Qc)
assert sp.expand(m1 - phi_c * mu_c) == 0
assert sp.expand(m2 - (phi_c * (v_c + mu_c ** 2) - (phi_c * mu_c) ** 2)) == 0

phi_eff = phi / (1 + v / mu ** 2)
rel_var = sp.simplify((Q - N) / (N * (Q - 1)) * pop_var / pop_mean ** 2)
assert sp.simplify(rel_var - (Q - N) / (N * (Q - 1)) * (1 / phi_eff - 1)) == 0
print("2. Relative variance of the step = (Q-N)/(N (Q-1)) (1/phi_eff - 1), "
      "phi_eff = phi/(1 + c^2)  [OK]")

A = 1 / phi_eff - 1
N_step = sp.solve(sp.Eq((Q - N) / (N * (Q - 1)) * A, eps ** 2), N)[0]
assert sp.simplify(N_step - Q * A / (A + eps ** 2 * (Q - 1))) == 0
assert sp.simplify(sp.limit(N_step, Q, sp.oo) - A / eps ** 2) == 0
print("   N for relative precision eps: Q A/(A + eps^2 (Q-1)), A = 1/phi_eff - 1; "
      "-> A/eps^2 as Q -> oo  [OK]")

# Two kinds of change: a share w of the changed quartets change type, with
# change D_t; the rest change length only, with change D_l.  Then
# phi_eff = phi (E delta)^2 / E delta^2 runs from w phi (D_l -> 0) to phi
# (D_l = D_t).
w, Dt, Dl = sp.symbols("w D_t D_l", positive=True)
phi_eff_two = phi * (w * Dt + (1 - w) * Dl) ** 2 / (w * Dt ** 2 + (1 - w) * Dl ** 2)
assert sp.simplify(phi_eff_two.subs(Dl, 0) - w * phi) == 0
assert sp.simplify(phi_eff_two.subs(Dl, Dt) - phi) == 0
print("   two kinds of change: phi_eff runs from (type share) to (changed share)  [OK]")

# Visibility: (1 - phi)^N <= delta  <=>  N >= ln(delta)/ln(1 - phi), and
# ln(delta)/ln(1 - phi) -> ln(1/delta)/phi as phi -> 0.
N_see = sp.log(delta) / sp.log(1 - phi)
assert sp.simplify(sp.limit(N_see * phi, phi, 0) - sp.log(1 / delta)) == 0
print("   N to see the move with probability 1 - delta: ln(delta)/ln(1-phi) "
      "~ ln(1/delta)/phi  [OK]")

# ---------------------------------------------------------------------------
# 3. Position error against the position on all quartets.
#
# The position is linear in s_2^2 - s_1^2 and s_3^2 - s_1^2 (fact 1 of the
# placement derivation), and each difference is a sample mean over the same
# quartets.  Its standard deviation is sigma sqrt((Q-N)/(N (Q-1))) by section
# 1, with sigma the spread of the per-quartet differences.  The linear map of
# the anchor triangle turns it into a position error g sigma sqrt(...); g is a
# property of the triangle and is not derived here.
g, sigma, h, z, kappa = sp.symbols("g sigma h z kappa", positive=True)
B = (z * g * sigma / h) ** 2
N_pos = sp.solve(sp.Eq(g * sigma * sp.sqrt((Q - N) / (N * (Q - 1))), h / z), N)[0]
assert sp.simplify(N_pos - Q * B / (B + Q - 1)) == 0
assert sp.simplify(sp.limit(N_pos, Q, sp.oo) - B) == 0
print("3. N for position error h/z: Q B/(B + Q - 1), B = (z g sigma/h)^2; "
      "-> B, free of m, for fixed h  [OK]")

# A cell that is a multiple kappa of a step: h = kappa phi mu.
B_step = B.subs(h, kappa * phi * mu)
assert sp.simplify(B_step * phi ** 2 - (z * g * sigma / (kappa * mu)) ** 2) == 0
print("   with h = kappa phi mu, B is proportional to 1/phi^2  [OK]")

# ---------------------------------------------------------------------------
# 4. The quartets one interchange changes.
#
# The edge separates the subtrees A, B (one side) from C, E (other side); the
# interchange exchanges B and C.  A quartet with n_A, n_B, n_C, n_E leaves in
# the four subtrees has the edge on its central path before the move exactly
# when n_A + n_B = 2, and after it exactly when n_A + n_C = 2
# (test_quartet.test_nni_changes_the_quartets_of_its_edge checks this on
# trees by enumeration of every quartet).  A quartet in both sets keeps its
# central path, except (1, 1, 1, 1), which changes type.  So the changed set
# is the symmetric difference of the two sets, plus the a b c e quartets that
# change type.
a, b, ce_, e = sp.symbols("a b c e", positive=True)


def C2(x):
    return x * (x - 1) / 2


S = (C2(a + b) * C2(ce_ + e) + C2(a + ce_) * C2(b + e)
     - 2 * (C2(a) * C2(e) + a * b * ce_ * e + C2(b) * C2(ce_)) + a * b * ce_ * e)
count = 0
for nA, nB, nC, nE in itertools.product(range(5), repeat=4):
    if nA + nB + nC + nE != 4:
        continue
    before, after = nA + nB == 2, nA + nC == 2
    if before != after or (nA, nB, nC, nE) == (1, 1, 1, 1):
        count += (sp.binomial(a, nA) * sp.binomial(b, nB)
                  * sp.binomial(ce_, nC) * sp.binomial(e, nE))
assert sp.expand(sp.expand_func(count) - S) == 0
print("4. Quartets changed by one interchange: S(a, b, c, e) as stated  [OK]")


def S_int(a_, b_, c_, e_):
    return int(S.subs({a: a_, b: b_, ce_: c_, e: e_}))


# The smallest S over all splits a + b + c + e = m with every part >= 1.
# Checked by enumeration of every split for the sizes below; not proved here.
m = sp.symbols("m", positive=True)
assert sp.expand(S.subs({a: 1, b: 1, ce_: 1, e: m - 3}) - (m - 3) ** 2) == 0
for mm in (8, 13, 20, 31):
    smallest = min(S_int(x, y, w_, mm - x - y - w_)
                   for x in range(1, mm) for y in range(1, mm) for w_ in range(1, mm)
                   if mm - x - y - w_ >= 1)
    assert smallest == (mm - 3) ** 2
q_all = sp.expand_func(sp.binomial(m, 4))
assert sp.limit((m - 3) ** 2 / q_all * m ** 2, m, sp.oo) == 24
print("   smallest S = (m - 3)^2 at a = b = c = 1 (checked for m = 8, 13, 20, 31); "
      "share ~ 24/m^2  [OK]")

# Complete balanced tree: the edge above a cherry has a = b = 1, a sibling
# clade of c = 2 and e = m - 4.
S_bal = sp.expand(S.subs({a: 1, b: 1, ce_: 2, e: m - 4}))
assert sp.expand(S_bal - (2 * m ** 2 - 15 * m + 29)) == 0
assert sp.limit(S_bal / q_all * m ** 2, m, sp.oo) == 48
print("   balanced, edge above a cherry: 2 m^2 - 15 m + 29, share ~ 48/m^2  [OK]")

# Caterpillar: the edge after spine position k has subtrees of k - 1 and 1
# leaves on one side and 1 and m - k - 1 on the other.
k, u = sp.symbols("k u", positive=True)
S_cat_keep = sp.factor(sp.expand(S.subs({a: k - 1, b: 1, ce_: 1, e: m - k - 1})))
assert sp.expand(S_cat_keep - (k - 1) * (m - 3) * (m - k - 1)) == 0
lead_keep = sp.limit((S_cat_keep / q_all).subs(k, u * m) * m, m, sp.oo)
assert sp.simplify(lead_keep - 24 * u * (1 - u)) == 0
S_cat_swap = sp.expand(S.subs({a: 1, b: k - 1, ce_: 1, e: m - k - 1}))
lead_swap = sp.limit((S_cat_swap / q_all).subs(k, u * m), m, sp.oo)
assert sp.simplify(lead_swap - 6 * u ** 2 * (1 - u) ** 2) == 0
print("   caterpillar: (k-1)(m-3)(m-k-1), share ~ 24 u (1-u)/m; the other "
      "interchange ~ 6 u^2 (1-u)^2  [OK]")

# ---------------------------------------------------------------------------
# 5. Slides.  A change of the length of an internal edge changes the central
# length of the quartets whose central path holds the edge, n_A + n_B = 2.
count_slide = sum(sp.binomial(a, nA) * sp.binomial(b, nB)
                  * sp.binomial(ce_, nC) * sp.binomial(e, nE)
                  for nA, nB, nC, nE in itertools.product(range(5), repeat=4)
                  if nA + nB + nC + nE == 4 and nA + nB == 2)
assert sp.expand(sp.expand_func(count_slide) - C2(a + b) * C2(ce_ + e)) == 0
print("5. A slide of an internal edge changes C(a+b,2) C(c+e,2) central lengths  [OK]")

# ---------------------------------------------------------------------------
# The rules at the smallest share.  Rule 2 needs N ~ 1/phi_eff and rule 3 with
# a cell tied to the step needs B ~ 1/phi^2.  With phi of order 1/m^2, these
# are of order m^2 and m^4, and m^4 is a fixed multiple of Q = C(m, 4).
share_min = 24 / m ** 2
assert sp.limit((1 / share_min) / m ** 2, m, sp.oo) == sp.Rational(1, 24)
assert sp.limit((1 / share_min ** 2) / q_all, m, sp.oo) == sp.Rational(1, 24)
print("   at the smallest share: rule 2 ~ m^2/24, rule 3 with a step-sized cell "
      "~ Q/24 for each unit of B phi^2  [OK]")
