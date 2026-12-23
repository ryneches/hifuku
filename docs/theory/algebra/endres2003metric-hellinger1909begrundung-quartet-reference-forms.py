"""The forms in which the quartet reference evaluates the divergence and the rate term.

The quartet reference (hifuku.metric.quartet_reference) computes two
quantities in forms that differ from the definitions in the derivations.  The
forms avoid the subtraction of nearly equal numbers.  This script derives that
each form equals its definition.

  1. The divergence.  With L(p, q) = p ln(2p/(p+q)) + q ln(2q/(p+q)) of
     endres2003metric (Definition 1), JSD_q in bits is sum_k L(P_k, Q_k) /
     (2 ln 2) (endres2003metric-lin1991divergence-quartet-jsd.py, section 5).
     Since 2p/(p+q) = 1 + (p - q)/(p + q),
         L(p, q) = p log1p(e) + q log1p(-e),   e = (p - q)/(p + q).
     With m = (p + q)/2, p = m (1 + e) and q = m (1 - e), so
         L(p, q) = m [(1 + e) ln(1 + e) + (1 - e) ln(1 - e)] >= 0,
     and L is 0 only at e = 0.  The entropy form H(M) - (H(P) + H(Q))/2
     subtracts terms of size one to get a result of size e^2.  The log1p
     form gives each term a relative error of a few unit roundoffs, and
     log1p(0) = 0 exactly, so the divergence of two equal distributions is
     exactly 0.
  2. The rate term.  H^2 = 1 - 2 sqrt(s1 s2)/(s1 + s2)
     (endres2003metric-tavare1986-quartet-scale-and-rate.py, section 3) is
         H^2 = (sqrt(s1) - sqrt(s2))^2 / (s1 + s2),
     a ratio of non-negative terms with no subtraction of nearly equal
     numbers, which is exactly 0 when s1 = s2.

Ref: endres2003metric (Definition 1, the function L).
Ref: hellinger1909begrundung (the squared distance as 1 minus the affinity).
"""
import sympy as sp

p, q = sp.symbols("p q", positive=True)
e, m = sp.symbols("e m", real=True)

# ---------------------------------------------------------------------------
# 1. The divergence.

L = p * sp.log(2 * p / (p + q)) + q * sp.log(2 * q / (p + q))
ratio = (p - q) / (p + q)
assert sp.simplify(2 * p / (p + q) - (1 + ratio)) == 0
assert sp.simplify(2 * q / (p + q) - (1 - ratio)) == 0
L_log1p = p * sp.log(1 + ratio) + q * sp.log(1 - ratio)
assert sp.simplify(sp.expand_log(L - L_log1p, force=True)) == 0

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
print("1. L(p, q) = p log1p(e) + q log1p(-e), e = (p - q)/(p + q); "
      "L = m phi(e) with phi >= 0 and phi = 0 only at e = 0  [OK]")

# ---------------------------------------------------------------------------
# 2. The rate term.

s1, s2 = sp.symbols("s1 s2", positive=True)
H2_def = 1 - 2 * sp.sqrt(s1 * s2) / (s1 + s2)
H2_form = (sp.sqrt(s1) - sp.sqrt(s2)) ** 2 / (s1 + s2)
assert sp.simplify(H2_def - H2_form) == 0
assert H2_form.subs(s2, s1) == 0
print("2. 1 - 2 sqrt(s1 s2)/(s1 + s2) = (sqrt(s1) - sqrt(s2))^2 / (s1 + s2)  [OK]")
