"""Show when a fixed-point sum of elite gains equals the float64 sum, and
bound the difference elsewhere.

The two counters
----------------
When a candidate of fitness a improves an elite of fitness b (both float32),
the CUDA pool (hifuku/gpu_archive.py, _write_winners) records two things:

- the fixed-point gain g = floor(fl64(fl64(a - b) 2^B) + 1/2), an int64 in
  units of 2^-B log-likelihood, with B = GAIN_FIXED_BITS = 20;
- the float64 gain counter S, a float64 atomic sum of fl64(a - b) over every
  improvement, in an order the thread schedule sets.

The WGSL pool (hifuku/wgsl/archive.wgsl, fixed_gain) keeps only an exact
int64 sum G of its own gains g_W, and reports S_W = 2^-B G.  It forms g_W
from the exact difference D = a - b, which TwoSum gives as s + e with s and
e float32.  Scaled by 2^B, X = D 2^B = s' + e' exactly.  With
whole = floor(s') and part = s' - whole (exact), it sets
g_W = whole + e' when part = 0 and e' is an integer, and otherwise
g_W = whole + floor(fl32(fl32(part + e') + 1/2)).

Result
------
Let both counters start at zero.

(i) If |a|, |b| >= 2^3 and |D| < 2^32 for every improvement, then
    g = g_W = X exactly.  If also sum |D_i| < 2^33, every partial sum of the
    CUDA counter is exact in any order, so S = S_W.

(ii) If |D| < 2^43 and no value leaves the float32 range, then
    |g_W - X| <= 1 for every improvement, and for n improvements
    |S - S_W| <= n 2^-B + gamma_n sum |D_i|, with gamma_n = n u / (1 - n u)
    and u = 2^-53.  The number n and the sum are free here; a caller gives
    them.

The argument
------------
1. A float32 value is y = m 2^(e - t) with an integer significand
   2^(t-1) <= m < 2^t, t = 24 (higham2002accuracy, equation 2.1 and Table
   2.1).  So |y| < 2^e, and |y| >= 2^3 forces e >= 4.  Then y 2^B = m 2^(e - 4)
   is an integer.
2. So X is an integer for two such values.  It is a float64 value when
   |X| < 2^53, so fl64(a - b) = D and the scaling by 2^B is exact.
3. For an integer x with |x| < 2^52, x + 1/2 = (2x + 1) / 2 is a float64
   value, so fl64(x + 1/2) = x + 1/2 and floor gives x.  With item 2,
   g = X when |D| < 2^32.  For the WGSL gain, s and e are multiples of 2^-B
   in this range, so s' and e' are integers, part = 0, and g_W = X.
4. Every partial sum of the D_i is a multiple of 2^-B, and while its
   magnitude is below 2^33 it is an integer below 2^53 times 2^-B, so a
   float64 value.  Each addition of the CUDA counter, from zero, is then
   exact in any order, and S = 2^-B sum g_i = S_W.  The bound sum |D_i| < 2^33
   bounds every partial sum, whatever the order.
5. The WGSL gain outside item 3.  |D| < 2^43 gives |s'| < 2^63, so whole and
   the integers the kernel converts lie within the 64-bit range.  Write
   y = part + e' + 1/2 and y_hat for its float32 evaluation, so that
   X = whole + y - 1/2 and g_W - X = floor(y_hat) - (y - 1/2).
   a. If part != 0, then s' has a fractional part, so |s'| < 2^23 and
      |e'| <= ulp(s') / 2 <= 1/2.  Then |part + e'| < 2 and |y| < 3, and
      the two roundings of y_hat each err by at most 2^-23, half a unit in
      the last place below 4.
   b. If part = 0 and e' has a fractional part, then |e'| < 2^23, the first
      addition is exact, and the second, of a value below 2^23 + 1, errs by
      at most 1/2.
   In both cases |y_hat - y| <= delta <= 1/2.  Since
   y_hat - 1 < floor(y_hat) <= y_hat, g_W - X lies in
   (-1/2 - delta, 1/2 + delta], so |g_W - X| <= 1.
6. The CUDA counter is a float64 sum of n terms fl64(D_i), each rounded once
   before the sum.  Each term passes through at most n roundings, so by
   Lemma 3.1 the computed sum differs from sum D_i by at most
   gamma_n sum |D_i| (higham2002accuracy, section 4.2, bound 4.4, with the
   first rounding of each term counted).  With item 5, |2^-B g_W,i - D_i| <=
   2^-B, and adding the two gives the bound of (ii).

Ref: higham2002accuracy (equation 2.1, Table 2.1, Lemma 3.1, section 4.2).
Used in hifuku/wgsl/archive.wgsl and hifuku.precision.gain_error.
"""
import sympy as sp

t, B = 24, 20
F_exp = 3

# 1. y = m 2^(e - t) with e = F_exp + 1 + k, k >= 0: y 2^B is an integer.
m = sp.Symbol("m", integer=True, positive=True)
k = sp.Symbol("k", integer=True, nonnegative=True)
scaled = sp.simplify(m * 2**(F_exp + 1 + k - t) * 2**B)
assert F_exp + 1 - t + B == 0
assert scaled == m * 2**k and scaled.is_integer
print(f"1. |y| >= 2^{F_exp} gives e >= {F_exp + 1}, and y 2^{B} = m 2^k "
      "is an integer")

# 2. The difference of two such values, scaled, is an integer.
m2 = sp.Symbol("m2", integer=True, positive=True)
k2 = sp.Symbol("k2", integer=True, nonnegative=True)
assert sp.simplify(m * 2**k - m2 * 2**k2).is_integer
print("2. X = D 2^B is an integer, so it is a float64 value while it is "
      "below 2^53 in magnitude")

# 3. floor(x + 1/2) = x for an integer x, and x + 1/2 needs 53 bits when
#    |x| < 2^52: 2x + 1 < 2^53.
x = sp.Symbol("x", integer=True)
assert sp.floor(x + sp.Rational(1, 2)) == x
assert 2 * (2**52 - 1) + 1 < 2**53
assert 52 - B == 32
print("3. floor(x + 1/2) = x, and x + 1/2 is a float64 value for |x| < 2^52, "
      "that is |D| < 2^32")

# 4. A multiple n 2^-B of 2^-B with |n| < 2^53 is a float64 value.
#    |partial sum| < 2^33 gives |n| < 2^(33 + B) = 2^53.
assert 33 + B == 53
print("4. partial sums below 2^33 are multiples of 2^-20 with a 53-bit "
      "significand, so every addition from zero is exact")

# 5. The range, and the interval of g_W - X.
assert 43 + B == 63
# a. A float32 with a fractional part is below 2^(t - 1).  Its largest unit
#    in the last place, on [2^(t-2), 2^(t-1)), is 2^((t - 2) - (t - 1)), and
#    the error term of TwoSum is at most half of it (Theorem 2.2).
ulp_largest = sp.Integer(2)**((t - 2) - (t - 1))
assert ulp_largest == sp.Rational(1, 2) and ulp_largest / 2 <= sp.Rational(1, 2)
# Rounding a value below 4 in float32 errs by at most 2^(2 - t), twice:
assert 2 * sp.Rational(2**2, 2**t) <= sp.Rational(1, 2)
# b. Rounding a value below 2^(t - 1) + 1 < 2^t errs by at most 1/2.
assert sp.Rational(2**(t - 1), 2**(t - 1)) / 2 == sp.Rational(1, 2)
# The interval: floor(y_hat) in (y_hat - 1, y_hat], |y_hat - y| <= delta.
y, delta = sp.symbols("y delta", real=True)
low = (y - delta - 1) - (y - sp.Rational(1, 2))
high = (y + delta) - (y - sp.Rational(1, 2))
assert sp.simplify(low - (-sp.Rational(1, 2) - delta)) == 0
assert sp.simplify(high - (sp.Rational(1, 2) + delta)) == 0
assert high.subs(delta, sp.Rational(1, 2)) == 1
print("5. for |D| < 2^43, g_W - X lies in (-1/2 - delta, 1/2 + delta] with "
      "delta <= 1/2, so |g_W - X| <= 1")

# 6. The general bound, with n and the sum free.
n, s = sp.symbols("n s", positive=True)
u = sp.Rational(1, 2**53)
gamma_n = n * u / (1 - n * u)
bound = n * sp.Rational(1, 2**B) + gamma_n * s
d = sp.Symbol("d")
first_order = sp.series((1 + d)**n, d, 0, 2).removeO() - 1
assert sp.simplify(first_order - n * d) == 0
print("6. |S - S_W| <=", bound)
