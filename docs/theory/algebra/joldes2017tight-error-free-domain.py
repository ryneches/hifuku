"""Derive the domains on which TwoSum and TwoProduct are exact on a device that
may flush subnormal values to zero.

TwoSum returns s = RN(a + b) and e with s + e = a + b exactly; TwoProduct
returns p = RN(a b) and e with p + e = a b exactly.  Both rest on e being a
floating-point number.  Joldes, Muller and Popescu (joldes2017tight, p. 3)
assume an unlimited exponent range, and state that the error of a product is a
floating-point number when e_a + e_b >= e_min + p - 1, which holds with
gradual underflow.

A WGSL implementation may replace a subnormal value, consumed or produced by
an operation, with zero.  On such a device a subnormal operand, result or
error is lost, so the error-free transformation is exact only if every one of
them is zero or normal.  The argument for a sufficient condition:

1. A floating-point number x with exponent e_x (2^e_x <= |x| < 2^(e_x + 1))
   and precision p is an integer multiple of its unit 2^(e_x - p + 1).
2. A nonzero integer multiple of 2^e_min has magnitude at least 2^e_min, the
   smallest normal value, so it is never subnormal.
3. TwoSum: if a and b are each zero or have unit at least 2^e_min, then a, b,
   a + b and every rounded result are multiples of 2^e_min, and so is the
   error e = a + b - s.  Each is zero or normal.  Unit at least 2^e_min means
   e_x >= e_min + p - 1, which |x| >= 2^(e_min + p - 1) guarantees.
4. TwoProduct, for normal factors a and b (a subnormal factor may itself be
   flushed when it is consumed): a b is a multiple of the product of the two units,
   2^(e_a + e_b - 2p + 2), and so is the error e = a b - p.  That unit is at
   least 2^e_min when e_a + e_b >= e_min + 2p - 2.  Since
   |a b| < 2^(e_a + e_b + 2), and exponents are integers, |a b| >=
   2^(e_min + 2p - 1) guarantees it.  The rounded product p is at least as
   large as the error's unit, so it is normal too.

The argument is a sufficient condition.  The bounds are the constants
FF_TWO_SUM_MIN and FF_TWO_PROD_MIN.

No measured number enters.  p and e_min are free integer symbols, and the
float32 values p = 24 and e_min = -126 are substituted only at the end.

Ref: joldes2017tight (p. 3, the condition on e_a + e_b under an unlimited
exponent range).  The flush of subnormal values to zero is permitted by the
WGSL specification (section 15.7).
Implemented in hifuku.precision.FF_TWO_SUM_MIN and FF_TWO_PROD_MIN, which
compute the two thresholds from e_min and p of numpy.finfo(numpy.float32).
"""
import sympy as sp

p, e_min, e_x, e_a, e_b, k = sp.symbols("p e_min e_x e_a e_b k", integer=True)

# 3. TwoSum.  The unit of x is 2^(e_x - p + 1); it is at least 2^e_min when
#    e_x - p + 1 >= e_min.  |x| >= 2^(e_min + p - 1) gives e_x >= e_min + p - 1
#    directly, since 2^e_x <= |x| < 2^(e_x + 1) and e_x is an integer.
unit_exponent = e_x - p + 1
sum_threshold = e_min + p - 1                      # log2 of FF_TWO_SUM_MIN
assert sp.simplify(unit_exponent.subs(e_x, sum_threshold) - e_min) == 0

# 4. TwoProduct.  The unit of a b is 2^(e_a - p + 1) 2^(e_b - p + 1).
product_unit = (e_a - p + 1) + (e_b - p + 1)
assert sp.expand(product_unit - (e_a + e_b - 2 * p + 2)) == 0
# It is at least 2^e_min when e_a + e_b >= e_min + 2p - 2.
needed = e_min + 2 * p - 2
assert sp.simplify(product_unit.subs(e_a, needed - e_b) - e_min) == 0
# |a b| < 2^(e_a + e_b + 2): with |a b| >= 2^L, e_a + e_b + 2 > L, so for
# integers e_a + e_b >= L - 1.  Setting L - 1 = e_min + 2p - 2 gives L.
prod_threshold = needed + 1                        # log2 of FF_TWO_PROD_MIN
assert sp.simplify(prod_threshold - (e_min + 2 * p - 1)) == 0
# For integers, s + 2 > L is the same as s >= L - 1: check with s = L - 1 + k.
s = prod_threshold - 1 + k
assert sp.simplify((s + 2) - prod_threshold - (k + 1)) == 0      # s + 2 > L  <=>  k + 1 > 0
for value in range(-4, 5):
    assert ((value + 1) > 0) == (value >= 0)                      # k + 1 > 0  <=>  k >= 0

# With gradual underflow the product's error needs only e_a + e_b >= e_min + p - 1
# (joldes2017tight, p. 3): flushing subnormal values raises the bound by p - 1.
assert sp.simplify(needed - (e_min + p - 1) - (p - 1)) == 0

float32 = {p: 24, e_min: -126}
two_sum_min = sp.Integer(2) ** sum_threshold.subs(float32)
two_prod_min = sp.Integer(2) ** prod_threshold.subs(float32)
assert two_sum_min == sp.Rational(1, 2 ** 103)
assert two_prod_min == sp.Rational(1, 2 ** 79)
print("TwoSum domain:     each operand zero or |x| >= 2^(e_min + p - 1) = 2^-103 for float32")
print("TwoProduct domain: |a b| >= 2^(e_min + 2p - 1) = 2^-79 for float32")
