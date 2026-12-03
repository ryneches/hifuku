"""Derive the error bound of the float-float reciprocal square root of the WGSL
engine.

The algorithm
-------------
For a float-float x = x_hi + x_lo with 2^-60 <= x <= 2^100:

- k = floor(e / 2), with x_hi = f 2^e and f in [1/2, 1) from frexp, and
  m = x 4^-k, both parts scaled by ldexp, so m_hi lies in [1/2, 2);
- y_0 = inverseSqrt(m_hi), the float32 builtin, as the high part;
- N times: y <- y + (y (1 - m y^2)) / 2, in float-float (Newton's method for
  f(y) = 1 / y^2 - m);
- the result is y 2^-k, both parts scaled by ldexp.

Result
------
With eps_m and eps_a the relative bounds of ff_mul and ff_add, the result
lies within a relative e_N + F of 1 / sqrt(x), where F = t (1 + t) / 2 +
2^-126 sqrt(2) 2^50, t = 2^-126 / 2^-60, covers a device that flushes
subnormal low parts, e_0 bounds the start and

    e_(n+1) = (3/2) e_n^2 + (1/2) e_n^3 + R(e_n),
    R(e) = (1 + e)/2 (rho_q (1 + e)^2 + eps_a D(e)) + eps_m (1 + e) D(e)
           + eps_a (1 + e) (1 + D(e)),
    rho_q = (1 + eps_m)^2 - 1,  D(e) = 2e + e^2 + rho_q (1 + e)^2 (1 + eps_a).

N is the smallest number of steps whose exact-arithmetic error, the
recurrence without R, is below 2^-48.

The argument
------------
1. The scaling and flushing.  ldexp is correctly rounded (w3c2026wgsl,
   section 15.7.4.1), so it is exact whenever its result is normal, and
   1 / sqrt(x) = 2^-k / sqrt(m) exactly, with -30 <= k <= 50.  A device may
   flush a subnormal input or output of any operation (section 15.7.2), and
   a low part can be subnormal however large its high part is.  A flushed
   low part of x changes x by less than 2^-126, a relative t = 2^-66 for
   x >= 2^-60, which moves 1 / sqrt(x) by a relative t (1 + t) / 2 at most;
   Newton's method converges to the root of the changed value, so this term
   is not contracted.  Inside the iteration m_hi and y lie in [1/2, 2), and
   every low part that matters is above 2^-80.  The final scaling by 2^-k,
   k <= 50, can flush the low part of a result of at least 2^-50 / sqrt(2),
   a relative 2^-126 sqrt(2) 2^50 at most.
2. The start.  inverseSqrt has an error of at most 2 ULP (w3c2026wgsl,
   section 15.7.4.1).  On (1/sqrt(2), sqrt(2)] one ULP is at most 2^-23, so
   the relative error is at most 2^-22 sqrt(2).  The low part of m is at
   most half a unit of m_hi, which is at most 2^-24 relative to m_hi in
   [1/2, 2), and a relative change t of m moves 1 / sqrt(m) by at most a
   relative t / 2 (1 + t); the bound below takes 2^-24 (1 + 2^-22), which is
   larger.
3. One exact step.  If y = r (1 + e) with r = 1 / sqrt(m), the step gives
   r (1 - (3/2) e^2 - (1/2) e^3).  Checked below.  The error contracts
   quadratically, so the rounding of an earlier step enters later steps only
   through e_n.
4. The rounding of one step.  q = m y^2 by two ff_mul carries a relative
   rho_q; 1 - q by ff_add adds eps_a of its magnitude, at most D(e); the
   product with y adds eps_m of its magnitude; the halving is exact; the last
   ff_add adds eps_a of |y + y d / 2| <= r (1 + e)(1 + D(e)).  R(e) is the sum
   relative to r.

No measured number enters.  eps_m and eps_a are free symbols; 2 ULP is the
bound the specification states.

Ref: w3c2026wgsl (section 15.7.4.1, inverseSqrt and ldexp); joldes2017tight
(Algorithm 6, AccurateDWPlusDW; Algorithm 10, DWTimesDW1);
muller2022formalization (Theorems 2.7 and 2.8).
Implemented in hifuku.constants.FF_RSQRT_NEWTON_STEPS,
hifuku.precision.ff_rsqrt_error and hifuku/wgsl/ff_rsqrt.wgsl.
"""
import sympy as sp

# 1. The scaling: with x in [2^-60, 2^100], the frexp exponent e lies in
#    [-59, 101], k = floor(e / 2) in [-30, 50], and m_hi = f 2^(e - 2k) in
#    [1/2, 2).  The flush terms are relative to the smallest x and the
#    smallest result, 2^-50 / sqrt(2).
for e in range(-59, 102):
    k = e // 2
    assert e - 2 * k in (0, 1)
    assert -30 <= k <= 50
t = sp.Rational(1, 2**126) / sp.Rational(1, 2**60)
assert t == sp.Rational(1, 2**66)
# A relative change of x within t moves 1 / sqrt(x) by at most t (1 + t) / 2:
# checked for a decrease, the larger of the two sides, at t = 2^-66.
assert 1 / sp.sqrt(1 - t) - 1 <= t * (1 + t) / 2
F = t * (1 + t) / 2 + sp.Rational(1, 2**126) * sp.sqrt(2) * 2**50
print("1. m_hi in [1/2, 2), -30 <= k <= 50, flush term F =", sp.N(F, 4))

# 2. The start.
ulp_max = sp.Rational(1, 2**23)
start_builtin = 2 * ulp_max * sp.sqrt(2)          # 2 ULP over the smallest y
low_part = sp.Rational(1, 2**24) * (1 + sp.Rational(1, 2**22))
e0 = (1 + start_builtin) * (1 + low_part) - 1
print("2. e_0 <=", sp.N(e0, 4))

# 3. One exact step.
e, r = sp.symbols("e r", positive=True)
y = r * (1 + e)
m = 1 / r**2
step = y + y * (1 - m * y**2) / 2
assert sp.expand(step / r - (1 - sp.Rational(3, 2) * e**2 - e**3 / 2)) == 0
print("3. one exact step: e -> -(3/2) e^2 - (1/2) e^3")

# The number of steps: the exact recurrence from e_0 until below 2^-48.
target = sp.Rational(1, 2**48)
err, N = e0, 0
while err >= target:
    err = sp.Rational(3, 2) * err**2 + err**3 / 2
    N += 1
assert N == 2
print("   N =", N, " exact-arithmetic error after N steps:", sp.N(err, 4))

# 4. The rounding of one step.
eps_m, eps_a = sp.symbols("eps_m eps_a", positive=True)
rho_q = (1 + eps_m)**2 - 1
D = 2 * e + e**2 + rho_q * (1 + e)**2 * (1 + eps_a)
R = ((1 + e) / 2 * (rho_q * (1 + e)**2 + eps_a * D) + eps_m * (1 + e) * D
     + eps_a * (1 + e) * (1 + D))
recurrence = sp.Rational(3, 2) * e**2 + e**3 / 2 + R
print("4. e_(n+1) <=", recurrence)
# The recurrence is a polynomial in e, eps_m and eps_a with positive
# coefficients, so it increases in e, and the bound of a step follows from
# the bound of its input.
coefficients = sp.Poly(sp.expand(recurrence), e, eps_m, eps_a).coeffs()
assert all(c > 0 for c in coefficients)
print("   every coefficient of the recurrence is positive:", len(coefficients), "terms")
