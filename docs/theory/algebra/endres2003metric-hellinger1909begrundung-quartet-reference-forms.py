"""The forms in which the quartet reference evaluates the divergence and the rate term.

The quartet reference (hifuku.metric.quartet_reference) computes two
quantities in forms that differ from the definitions in the derivations.  The
forms avoid the subtraction of nearly equal numbers.  This script derives that
each form equals its definition, and bounds the rounding error of the
reference distance.

  1. The divergence.  With L(p, q) = p ln(2p/(p+q)) + q ln(2q/(p+q)) of
     endres2003metric (Definition 1), JSD_q in bits is sum_k L(P_k, Q_k) /
     (2 ln 2) (endres2003metric-lin1991divergence-quartet-jsd.py, section 5).
     Since 2p/(p+q) = 1 + (p - q)/(p + q),
         L(p, q) = p log1p(e) + q log1p(-e),   e = (p - q)/(p + q).
     For p, q > 0, e lies in (-1, 1).  In floating point, e rounds to -1 when
     p is below about u q.  log1p(-1) is not finite, and the term is then
     computed as p ln(2p/(p+q)), which is the same quantity.  With
     m = (p + q)/2, p = m (1 + e) and q = m (1 - e), so
         L(p, q) = m [(1 + e) ln(1 + e) + (1 - e) ln(1 - e)] >= 0,
     and L is 0 only at e = 0.  log1p(0) = 0 exactly, so the divergence of
     two equal distributions is exactly 0.
  2. The rate term.  H^2 = 1 - 2 sqrt(s1 s2)/(s1 + s2)
     (endres2003metric-tavare1986-quartet-scale-and-rate.py, section 3) is
         H^2 = (sqrt(s1) - sqrt(s2))^2 / (s1 + s2),
     a ratio of non-negative terms, which is exactly 0 when s1 = s2.
  3. The rounding error of the reference distance, to first order in the
     unit roundoff u.  The result is
         |Delta d^2| <= (gamma_(N-1) + 10 u + u_f) d^2
                        + (1 - rho) A + rho B,
         A = (3 / ln 2 + 14) u + 6 u_f + G_max (delta_1 + delta_2),
         B = (sigma_1 + sigma_2) / 4 + 2 u,
     and |Delta d| <= |Delta d^2| / (2 d) + u d for d > 0.  delta_i is the
     relative error of the scaled lengths of tree i and G_max the bound on
     |x dJ/dx| (lin1991divergence-higham2002accuracy-quartet-mean-length-
     sensitivity.py, sections 4 and 6).  sigma_i = gamma_(N-1) + gamma_(k-1)
     + 2u is the relative error of the mean quartet length s_i.  For given
     distributions, the evaluation of one divergence has the error
         |Delta JSD_q| <= (3 / ln 2 + 8) u + 2 u_f + (u_f + u) JSD_q,
     and the rounding of the two distributions adds 6u + 4 u_f.

Underived, carried as a free symbol: u_f, the relative error of the library
functions exp, log and log1p.  The basic operations +, -, *, / and sqrt are
correctly rounded, with relative error at most u (higham2002accuracy,
section 2.2, the standard model).  Products of error terms are dropped.

Ref: endres2003metric (Definition 1, the function L).
Ref: hellinger1909begrundung (the squared distance as 1 minus the affinity).
Ref: higham2002accuracy (section 2.2, the standard model; Lemma 3.1,
     gamma_n; Eq. 4.4, recursive summation).
"""
import sympy as sp

p, q = sp.symbols("p q", positive=True)

# ---------------------------------------------------------------------------
# 1. The divergence.

L = p * sp.log(2 * p / (p + q)) + q * sp.log(2 * q / (p + q))
ratio = (p - q) / (p + q)
assert sp.simplify(2 * p / (p + q) - (1 + ratio)) == 0
assert sp.simplify(2 * q / (p + q) - (1 - ratio)) == 0
L_log1p = p * sp.log(1 + ratio) + q * sp.log(1 - ratio)
assert sp.simplify(sp.expand_log(L - L_log1p, force=True)) == 0
# For positive p and q, (p + q) - (p - q) = 2q > 0 and (p + q) + (p - q)
# = 2p > 0, so e is strictly inside (-1, 1).
assert sp.simplify((p + q) - (p - q) - 2 * q) == 0
assert sp.simplify((p + q) + (p - q) - 2 * p) == 0

mm = sp.Symbol("m", positive=True)
ee = sp.Symbol("e", real=True)
L_m = (mm * (1 + ee)) * sp.log(1 + ee) + (mm * (1 - ee)) * sp.log(1 - ee)
sub = {p: mm * (1 + ee), q: mm * (1 - ee)}
assert sp.simplify(ratio.subs(sub) - ee) == 0
assert sp.simplify(L_log1p.subs(sub) - L_m) == 0
# phi(e) = (1+e) ln(1+e) + (1-e) ln(1-e) on (-1, 1): phi(0) = 0, phi'(0) = 0,
# and phi'' = 2 / (1 - e^2) > 0, so phi >= 0 with equality only at e = 0.
phi = (1 + ee) * sp.log(1 + ee) + (1 - ee) * sp.log(1 - ee)
assert phi.subs(ee, 0) == 0
assert sp.diff(phi, ee).subs(ee, 0) == 0
assert sp.simplify(sp.diff(phi, ee, 2) - 2 / (1 - ee ** 2)) == 0
print("1. L(p, q) = p log1p(e) + q log1p(-e), e = (p - q)/(p + q) in (-1, 1); "
      "L = m phi(e) with phi >= 0 and phi = 0 only at e = 0  [OK]")

# ---------------------------------------------------------------------------
# 2. The rate term.

s1, s2 = sp.symbols("s1 s2", positive=True)
H2_def = 1 - 2 * sp.sqrt(s1 * s2) / (s1 + s2)
H2_form = (sp.sqrt(s1) - sp.sqrt(s2)) ** 2 / (s1 + s2)
assert sp.simplify(H2_def - H2_form) == 0
assert H2_form.subs(s2, s1) == 0
print("2. 1 - 2 sqrt(s1 s2)/(s1 + s2) = (sqrt(s1) - sqrt(s2))^2 / (s1 + s2)  [OK]")

# ---------------------------------------------------------------------------
# 3. The rounding error.
#
# (a) One term t = a log1p(e) with a = p, or a = q and -e in place of e.  The
#     computed e carries a relative error of at most 3u: one subtraction, one
#     addition and one division.  A relative error theta of e changes
#     log1p(e) by e theta / (1 + e), so t by a e theta / (1 + e) = m e theta,
#     because a = m (1 + e).  The factor 1 / (1 + e), which is large near
#     e = -1, cancels.  So the error from e is at most 3u m.  log1p and the
#     product add (u_f + u) |t|.  When e rounds to -1 the term is
#     a ln(2a / (p + q)): 2a is exact, the sum and the division add 2u to the
#     argument, so 2u a <= 3u m to t, and the log and the product again add
#     (u_f + u) |t|.

u, uf = sp.symbols("u u_f", positive=True)
theta = sp.Symbol("theta", real=True)
log1p_change = sp.diff(sp.log(1 + ee * (1 + theta)), theta).subs(theta, 0)
assert sp.simplify(log1p_change - ee / (1 + ee)) == 0
a_p = mm * (1 + ee)
assert sp.simplify(a_p * log1p_change - mm * ee) == 0

# (b) |t| <= 2 ln 2 m.  With y = 1 + e in (0, 2], |t| = m |y ln y|.  On
#     (0, 1], |y ln y| has its maximum 1/e at y = 1/e.  On [1, 2], y ln y
#     increases to 2 ln 2.  2 ln 2 > 1/e.
y = sp.Symbol("y", positive=True)
assert sp.solve(sp.diff(y * sp.log(y), y), y) == [sp.exp(-1)]
assert sp.simplify(sp.Abs((y * sp.log(y)).subs(y, sp.exp(-1))) - sp.exp(-1)) == 0
assert sp.diff(y * sp.log(y), y).subs(y, 1) > 0
assert (2 * sp.log(2) - sp.exp(-1)).evalf() > 0
T_MAX = 2 * sp.log(2)                     # |t| <= T_MAX m

# (c) The divergence, in units of m for one type, then summed over the three
#     types with sum_k m_k = 1.  The two terms, then their sum, which adds
#     u (|t_p| + |t_q|).  The running sum over the three types adds gamma_2
#     sum_k |L_k| with |L_k| <= 2 T_MAX m_k.  The division by 2 ln 2, with
#     ln 2 from the library, adds (u_f + u) JSD.
term = 3 * u + (uf + u) * T_MAX
per_type = 2 * term + u * 2 * T_MAX
sum_three = per_type + 2 * u * 2 * T_MAX
J_eval = sp.expand(sum_three / (2 * sp.log(2)))
assert sp.simplify(J_eval - ((3 / sp.log(2) + 8) * u + 2 * uf)) == 0
print("3a-c. |Delta JSD_q| <= (3/ln 2 + 8) u + 2 u_f + (u_f + u) JSD_q from "
      "the evaluation, for given distributions  [OK]")

# (d) The distributions.  off = exp(-x) / 3 has relative error u_f + u.  The
#     type of the tree gets 1 - 2 off, with absolute error u (1 - 2 off)
#     + 2 off (u_f + u).  1 - 2 off >= 1/3 >= off, so the relative error is
#     at most eta = 3u + 2 u_f.  An entry of 1/3 has error u.  The derivative
#     of sum_k L(p_k, q_k) in p_k is ln(2 p_k / (p_k + q_k)), so a relative
#     change eta of every p_k changes 2 ln 2 JSD by at most
#     eta sum_k |t_pk| <= eta T_MAX, and JSD by at most eta.  Both
#     distributions: 2 eta.
dL = sp.diff(L, p)
assert sp.simplify(sp.expand_log(dL - sp.log(2 * p / (p + q)), force=True)) == 0
eta = 3 * u + 2 * uf
J_dist = sp.expand(2 * eta * T_MAX / (2 * sp.log(2)))
assert sp.simplify(J_dist - (6 * u + 4 * uf)) == 0
print("3d. the rounding of the two distributions adds at most 6u + 4 u_f  [OK]")

# (e) The mean over N quartets.  Recursive summation of the N computed
#     divergences adds gamma_(N-1) d_s^2, the division by N adds u d_s^2, and
#     the scaled-length errors add G_max (delta_1 + delta_2) (mean-length
#     script, section 6).
gN, Gm, d1, d2, ds2 = sp.symbols("gamma_N G_max delta_1 delta_2 d_s2", positive=True)
mean_err = (gN + u) * ds2 + J_eval + (uf + u) * ds2 + J_dist + Gm * (d1 + d2)
A = (3 / sp.log(2) + 14) * u + 6 * uf + Gm * (d1 + d2)
assert sp.simplify(mean_err - ((gN + 2 * u + uf) * ds2 + A)) == 0

# (f) The rate term.  s_i has relative error sigma_i.  H^2 = 1 - sech(r/2)
#     with r = ln(s1/s2), and dH^2/dr = sech(r/2) tanh(r/2) / 2 <= 1/4,
#     because sech tanh has its maximum 1/2.  So the errors of s add
#     (sigma_1 + sigma_2)/4.  The evaluation: each sqrt adds u, so the
#     difference D = sqrt(s1) - sqrt(s2) has error u (sqrt(s1) + sqrt(s2))
#     + u |D|.  Its square has error 2 |D| times that, plus u D^2.
#     |D| (sqrt(s1) + sqrt(s2)) = |s1 - s2| <= s1 + s2, so after the division
#     the first part is at most 2u and the D^2 parts are 3u H^2.  The sum
#     s1 + s2 and the division add 2u H^2.  In all, 2u + 5u H^2.
r = sp.Symbol("r", real=True)
H2_r = 1 - sp.sech(r / 2)
assert sp.simplify(sp.diff(H2_r, r) - sp.sech(r / 2) * sp.tanh(r / 2) / 2) == 0
zz = sp.Symbol("z", real=True)
st = sp.sech(zz) * sp.tanh(zz)
# (sech tanh)' = sech (sech^2 - tanh^2) = sech (1 - sinh^2) / cosh^2, zero
# only at sinh z = +-1.  sech tanh is odd and goes to 0, so its maximum is
# at z = asinh(1), where cosh = sqrt(2).
assert sp.simplify((sp.diff(st, zz) - sp.sech(zz) * (1 - sp.sinh(zz) ** 2)
                    / sp.cosh(zz) ** 2).rewrite(sp.exp)) == 0
(z_peak,) = sp.solve(sp.Eq(sp.sinh(zz), 1), zz)
assert sp.simplify(sp.cosh(z_peak).rewrite(sp.exp) - sp.sqrt(2)) == 0
assert sp.simplify(st.subs(zz, z_peak).rewrite(sp.exp) - sp.Rational(1, 2)) == 0
D = sp.sqrt(s1) - sp.sqrt(s2)
assert sp.simplify(D * (sp.sqrt(s1) + sp.sqrt(s2)) - (s1 - s2)) == 0
H2s = sp.Symbol("H2", positive=True)
H2_eval = 2 * u + 3 * u * H2s + 2 * u * H2s
assert sp.simplify(H2_eval - (2 * u + 5 * u * H2s)) == 0
sg1, sg2 = sp.symbols("sigma_1 sigma_2", positive=True)
B = (sg1 + sg2) / 4 + 2 * u

# (g) The mixture d^2 = (1 - rho) d_s^2 + rho H^2: 1 - rho, the two products
#     and the sum add at most 3u d^2.  (1 - rho) d_s^2 <= d^2 and
#     rho H^2 <= d^2, so each relative part is bounded with d^2 in place of
#     (1 - rho) d_s^2 or rho H^2.
rho, dd2 = sp.symbols("rho d2", positive=True)
total = ((1 - rho) * mean_err.subs(ds2, dd2 / (1 - rho))
         + rho * (B + 5 * u * H2s).subs(H2s, dd2 / rho) + 3 * u * dd2)
claim = (gN + 10 * u + uf) * dd2 + (1 - rho) * A + rho * B
assert sp.simplify(sp.expand(total - claim)) == 0

# (h) The square root: d = sqrt(d^2) changes by Delta / (2 d) to first order
#     for a change Delta of d^2, and the rounding of sqrt adds u d.
dd, eps = sp.symbols("d epsilon", positive=True)
assert sp.simplify(sp.diff(sp.sqrt(dd ** 2 + eps), eps).subs(eps, 0) - 1 / (2 * dd)) == 0
print("3e-h. |Delta d^2| <= (gamma_(N-1) + 10u + u_f) d^2 + (1 - rho) A + rho B, "
      "A = (3/ln 2 + 14) u + 6 u_f + G_max (delta_1 + delta_2), "
      "B = (sigma_1 + sigma_2)/4 + 2u; |Delta d| <= |Delta d^2|/(2d) + u d  [OK]")
