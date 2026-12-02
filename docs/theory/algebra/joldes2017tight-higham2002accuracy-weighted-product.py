"""Derive the error bound of the WGSL product kernel, which multiplies site
likelihoods raised to their weights in float-float.

The kernel
----------
Each value is a high part h in [1/2, 1), a low part l, and an integer
exponent E: the value is (h + l) 2^E.  After every float-float product
(ff_mul, DWTimesDW1 of joldes2017tight) the kernel renormalizes: it scales h
and l by the power of two that brings h back to [1/2, 1), and it sets l to
zero when |l| < L_min (the constant FF_LOW_PART_MIN).  Each invocation raises
one site value to its weight w by the right-to-left binary method, and the
workgroup of W invocations multiplies their powers by a tree reduction of
W - 1 products.

Result
------
With eps the relative error bound of ff_mul and eps' = (1 + eps)(1 + 2 L_min)
- 1, the product of one workgroup g carries relative error at most

    delta_g = (1 + eps')^(K_g) - 1,    K_g = sum_(p in g) w_p + W - 1,

and its log is off by at most -log(1 - delta_g).  The host's float64
recursive sums of the reference terms and of the group logs add at most

    gamma_(n+3)(v) (sum_p w_p |l_p| + 2 log 2 sum_p w_p)
    + gamma_(G+3)(v) (sum_p w_p |l_p| + 2G)

for n patterns in G groups.

The argument
------------
1. Binary powering (Algorithm A of knuth1997seminumerical): squaring j
   rounds once, and its error reaches the result once for each later factor
   of Z that the result takes in; summed over the squarings and the
   multiplications of Y, the multiplicities total w.  Checked below for
   eight symbolic bits.
2. The domain.  The error-free transformations are exact on a device that
   flushes subnormal values when every operand is a multiple of 2^e_min
   (docs/theory/algebra/joldes2017tight-error-free-domain.py, item 3).  With
   h in [1/2, 1) and l zero or |l| >= L_min, every TwoProduct operand pair
   has |h h'| >= 1/4 >= FF_TWO_PROD_MIN, and every TwoSum operand is a
   multiple of 2^e_min.  Checked below with integer exponents.
3. The low part kept or set to zero.  Setting |l| < L_min to zero changes a
   value of magnitude at least 1/2 by a relative amount below 2 L_min.
4. Each product then carries a factor (1 + theta) with |theta| <= eps', and
   the workgroup product carries K_g such factors.  The log step is that of
   docs/theory/algebra/higham2002accuracy-felsenstein1981-pruning-rounding.py,
   item 5.
5. The host part.  Both host sums are recursive summations, (3.2), and the
   count is of every operation the host performs, including the rounding
   of log 2 and of hi + lo.  The magnitudes |l_p| are properties of the
   data, free symbols here, and not derived.  The host's log is a library
   function, not a basic operation of model (2.4); the bound assumes it is
   within one unit in the last place, two roundings of the model.

No measured number enters.  eps and L_min are free symbols; their values come
from muller2022formalization and from the choice L_min = 2^-79.

Ref: joldes2017tight (Algorithm 10, DWTimesDW1; p. 3, the exactness
condition); muller2022formalization (Theorems 2.7 and 2.8);
knuth1997seminumerical (section 4.6.3, Algorithm A, p. 462);
higham2002accuracy (Lemma 3.1; eqs. (3.2) and (3.5)).
Implemented in hifuku.constants.FF_LOW_PART_MIN,
hifuku.precision.weighted_product_log_error and hifuku/wgsl/product.wgsl.
"""
import sympy as sp


def gamma(k, unit):
    """gamma_k = k u / (1 - k u), higham2002accuracy Lemma 3.1."""
    return k * unit / (1 - k * unit)

# 1. Binary powering.  Bits b_0..b_7 of w.  The error of squaring j, which
#    forms Z = x^(2^(j+1)), reaches the result once for each factor x^(2^i)
#    with i > j that step A3 multiplies into Y, with multiplicity
#    2^(i - 1 - j).  Step A3 adds one rounding per set bit.
bits = sp.symbols("b0:8")
w = sum(b * 2**i for i, b in enumerate(bits))
squarings = sum(sum(bits[i] * 2**(i - 1 - j) for i in range(j + 1, 8)) for j in range(8))
assert sp.expand(squarings - sum(b * (2**i - 1) for i, b in enumerate(bits))) == 0
assert sp.expand(squarings + sum(bits) - w) == 0
print("1. binary powering: the multiplicities of all rounding errors sum to w")

# 2. The domain, with integer exponents.  A float32 value with exponent e
#    (2^e <= |x| < 2^(e+1)) is a multiple of its unit 2^(e - p + 1).
p, e_min = 24, -126
L_exp = sp.Integer(-79)                       # L_min = 2^L_exp


def unit(exponent):
    return exponent - p + 1


# The high part h in [1/2, 1) has exponent -1 and unit 2^-24.
h_unit = unit(-1)
# A low part with |l| >= L_min has exponent at least L_exp.
l_unit_min = unit(L_exp)
# TwoProduct of two high parts: |h h'| >= 1/4, at least FF_TWO_PROD_MIN = 2^(e_min + 2p - 1).
assert sp.Rational(1, 4) >= sp.Integer(2)**(e_min + 2 * p - 1)
# Its error is a multiple of the product of the units, 2^(2 h_unit) = 2^-48.
two_prod_error_unit = 2 * h_unit
# A cross term h l is a multiple of 2^(h_unit + l_unit_min) as an exact product,
# and its float32 rounding, if the compiler does not fuse it, has magnitude at
# least 2^(-1 + L_exp) and so is a multiple of unit(-1 + L_exp).
cross_exact_unit = h_unit + l_unit_min
cross_rounded_unit = unit(-1 + L_exp)
# Every operand of the TwoSum in ff_mul is a sum of such terms, so a multiple
# of the smallest of these units.
smallest = min(two_prod_error_unit, cross_exact_unit, cross_rounded_unit)
assert smallest >= e_min
print(f"2. every TwoSum operand is a multiple of 2^{smallest} (fused or not), "
      f"at least 2^e_min = 2^{e_min}; every TwoProduct has |h h'| >= 1/4")
# Without fusion the operands are multiples of 2^cross_rounded_unit = 2^-103,
# which is FF_TWO_SUM_MIN.
assert cross_rounded_unit == e_min + p - 1 == -103

# 3. The low part.  |l| < L_min and |value| >= 1/2 give a relative change
#    below L_min / (1/2) = 2 L_min.
L_min, value = sp.symbols("L_min value", positive=True)
change = L_min / value
assert sp.simplify(change.subs(value, sp.Rational(1, 2)) - 2 * L_min) == 0
assert sp.diff(change, value) < 0
print("3. setting a low part below L_min to zero changes a value >= 1/2 by less than 2 L_min")

# 4. The group bound.
eps, K = sp.symbols("eps K", positive=True)
eps_prime = (1 + eps) * (1 + 2 * L_min) - 1
delta = (1 + eps_prime)**K - 1
first_order = sp.series(delta.subs(K, 1), eps, 0, 2).removeO()
assert sp.simplify(sp.expand(first_order) - sp.expand((1 + eps) * (1 + 2 * L_min) - 1)) == 0
print("4. delta_g = ((1 + eps)(1 + 2 L_min))^K_g - 1, K_g = sum w_p + W - 1;",
      "log error <= -log(1 - delta_g)")

# 5. The host part.  Both host sums are recursive summations in float64,
#    one term after another, as in (3.2), with c = fl(log 2) computed once
#    (one rounding) and a log within one unit in the last place (two).
#
#    Reference: t_p = w_p (log m_p + E_p c).  The log part carries the log
#    (2), the addition (1) and the product by w_p (1); the exponent part
#    carries c (1), the product by E_p (1), the addition (1) and the product
#    by w_p (1).  At most 4 per term, and at most n - 1 additions of the sum:
#    gamma_(n+3)(v) times sum_p w_p (|log m_p| + |E_p| log 2).  With
#    m_p in [1/2, 1), |log m_p| <= log 2 and |E_p log 2| <= |l_p| + log 2, so
#    the magnitude is at most sum_p w_p |l_p| + 2 log 2 sum_p w_p.
#
#    Device side: sum_g log(fl(hi_g + lo_g)) + (sum_g e_g) c.  A group term
#    carries the addition hi + lo (1), the log (2) and at most G - 1
#    additions of the sum, then the final addition (1): G + 3.  The exponent
#    sum is an exact integer; its term carries c (1), the product (1) and the
#    final addition (1): 3 <= G + 3.  The group logs have |log(hi + lo)| <= 1
#    (hi + lo lies near [1/2, 1)), and the exponent term is at most
#    sum_p w_p |l_p| + G in magnitude, so this side is at most
#    gamma_(G+3)(v) (sum_p w_p |l_p| + 2G).
n_terms, G_terms = sp.symbols("n_terms G_terms", integer=True, positive=True)
reference_count = 4 + (n_terms - 1)
device_group_count = 1 + 2 + (G_terms - 1) + 1
assert sp.expand(reference_count - (n_terms + 3)) == 0
assert sp.expand(device_group_count - (G_terms + 3)) == 0
print("5. host roundings: reference n + 3, device side G + 3")
v, n, G, A, W_sum = sp.symbols("v n G A W_sum", positive=True)
host = (gamma(n + 3, v) * (A + 2 * sp.log(2) * W_sum)
        + gamma(G + 3, v) * (A + 2 * G))
print("   host part <=", host, "with A = sum_p w_p |l_p| and W_sum = sum_p w_p,",
      "properties of the data")
