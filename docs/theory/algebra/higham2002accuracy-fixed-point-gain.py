"""Show when a fixed-point sum of elite gains equals the float64 sum.

The two counters
----------------
When a candidate of fitness a improves an elite of fitness b (both float32),
the CUDA pool (hifuku/gpu_archive.py, _write_winners) records two things:

- the fixed-point gain g = floor(fl64(fl64(a - b) 2^B) + 1/2), an int64 in
  units of 2^-B log-likelihood, with B = GAIN_FIXED_BITS = 20;
- the float64 gain counter S, a float64 atomic sum of fl64(a - b) over every
  improvement, in an order the thread schedule sets.

The WGSL pool keeps only an exact int64 sum G of its own fixed-point gains
g_W, and reports S_W = 2^-B G.  It computes g_W from the exact difference
D = a - b, which TwoSum gives as two float32 words.

Result
------
Let F = 2^3.  If |a|, |b| >= F and |D| < 2^32 for every improvement, then
g = g_W = D 2^B exactly.  If also sum |D_i| < 2^33, every partial sum of
the CUDA counter is exact in any order, so S = S_W.

Otherwise, for n improvements, |S - S_W| <= n 2^-B + gamma_n sum |D_i|, with
gamma_n = n u / (1 - n u) and u = 2^-53, provided the WGSL rounding of each
gain is within one unit.  The number n and the sum are free here; a caller
gives them.

The argument
------------
1. A float32 value is y = m 2^(e - t) with an integer significand
   2^(t-1) <= m < 2^t, t = 24 (higham2002accuracy, equation 2.1 and Table
   2.1).  So |y| < 2^e, and |y| >= F = 2^3 forces e >= 4.  Then
   y 2^B = m 2^(e - 4) is an integer.
2. So D 2^B is an integer for two such values.  It is a float64 value when
   |D 2^B| < 2^53, so fl64(a - b) = D and the scaling by 2^B is exact.
3. For an integer x with |x| < 2^52, x + 1/2 = (2x + 1) / 2 is a float64
   value, so fl64(x + 1/2) = x + 1/2 and floor gives x.  With item 2,
   g = D 2^B when |D| < 2^32.  The WGSL pool forms the same integer from the
   exact D.
4. Every partial sum of the D_i is a multiple of 2^-B, and while its
   magnitude is below 2^33 it is an integer below 2^53 times 2^-B, so a
   float64 value.  Each addition of the CUDA counter is then exact, in any
   order, and S = 2^-B sum g_i = S_W.  The bound sum |D_i| < 2^33 bounds every
   partial sum, whatever the order.
5. In general, |2^-B g_W,i - D_i| <= 2^-B when the WGSL rounding is within
   one unit, and the CUDA counter is a float64 sum of n terms fl64(D_i), each
   rounded once before the sum.  Each term passes through at most n
   roundings, so by Lemma 3.1 the computed sum differs from sum D_i by at most
   gamma_n sum |D_i| (higham2002accuracy, section 4.2, bound 4.4, with the
   first rounding of each term counted).  Adding the two gives the bound.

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
D_scaled = sp.simplify(m * 2**k - m2 * 2**k2)
assert D_scaled.is_integer
print("2. D 2^B is an integer, so it is a float64 value while it is below "
      "2^53 in magnitude")

# 3. floor(x + 1/2) = x for an integer x, and x + 1/2 needs 53 bits when
#    |x| < 2^52: 2x + 1 < 2^53.
x = sp.Symbol("x", integer=True)
assert sp.floor(x + sp.Rational(1, 2)) == x
assert 2 * (2**52 - 1) + 1 < 2**53
print("3. floor(x + 1/2) = x, and x + 1/2 is a float64 value for |x| < 2^52, "
      "that is |D| < 2^32")

# 4. A multiple n 2^-B of 2^-B with |n| < 2^53 is a float64 value: its
#    significand n needs at most 53 bits.  |partial sum| < 2^33 gives
#    |n| < 2^(33 + B) = 2^53.
assert 33 + B == 53
print("4. partial sums below 2^33 are multiples of 2^-20 with a 53-bit "
      "significand, so every addition is exact")

# 5. The general bound, with n and the sum free.
n, s = sp.symbols("n s", positive=True)
u = sp.Rational(1, 2**53)
gamma_n = n * u / (1 - n * u)
bound = n * sp.Rational(1, 2**B) + gamma_n * s
# Lemma 3.1: n factors (1 + delta) with |delta| <= u give at most gamma_n.
delta = sp.Symbol("delta")
first_order = sp.series((1 + delta)**n, delta, 0, 2).removeO() - 1
assert sp.simplify(first_order - n * delta) == 0
print("5. |S - S_W| <=", bound)
