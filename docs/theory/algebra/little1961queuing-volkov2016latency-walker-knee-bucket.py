"""The walker count at the throughput knee, as a function of the walker's size,
for the bucketed cache of the walker probe (hifuku.walker_probe).

Little's law, as Volkov applies it to a GPU (2016, section 3.1, p. 22):
mean concurrency = mean latency x throughput.  The device reaches its peak
throughput lambda_peak when the work in flight is at least
X = W lambda_peak, with W the mean latency of a unit of work.  X belongs to
the device and the kernel.

Model.  One walker of size s keeps c s units of work in flight, with c a
constant of the kernel.  M walkers keep M c s.  In the latency-bound mode
throughput rises with M c s; it is at its peak from M c s = X on (Volkov's
two modes, section 3.5, pp. 26-28).  The knee is then
M_knee(s) = X / (c s): a power law in s of exponent -1.

The exponent is a consequence of the model, and a real kernel departs from
it: the change from one mode to the other is gradual, and throughput can fall
again at large working sets (section 6.7).  So the script carries a general
power law M_knee = A s**b, with A and b free symbols that the theory does not
fix, and checks:

1. Under the model, M_knee s is the same at every size, and b = -1.
2. The line through two measured points (s1, M1), (s2, M2) in log-log
   coordinates gives M_knee exactly at every s, for any power law.
3. A point measured at s1 and used unchanged at s is off by the factor
   (s / s1)**b.  Within a bucket that admits |log2(s / s1)| <= h octaves,
   the factor is at most 2**(|b| h): a factor of 2 for b = -1 and h = 1.
4. Under the model, a count below the knee by the factor f < 1 runs at
   the fraction f of the peak; a count above it runs at the peak.

No measured number enters; X, W, lambda_peak, c, A, b, h and f are symbols.
"""
import sympy as sp

s, s1, s2, c, X, W, lam = sp.symbols("s s_1 s_2 c X W lambda_peak", positive=True)
A, M, h, f = sp.symbols("A M h f", positive=True)
b = sp.symbols("b", real=True)

# 1. Little's law: the work in flight at the peak, and the knee under the model.
X_needed = W * lam
M_knee = X_needed / (c * s)
assert sp.simplify(M_knee * s - W * lam / c) == 0
exponent = sp.simplify(sp.diff(sp.log(M_knee), s) * s)
assert exponent == -1
print("1. M_knee = W lambda_peak / (c s): M_knee s is constant, exponent -1   ok")

# 2. Log-log interpolation between two points of a power law is exact.
power = lambda x: A * x ** b  # noqa: E731
M1, M2 = power(s1), power(s2)
t = (sp.log(s) - sp.log(s1)) / (sp.log(s2) - sp.log(s1))
interpolated = sp.exp(sp.log(M1) + t * (sp.log(M2) - sp.log(M1)))
assert sp.simplify(sp.expand_log(sp.log(interpolated) - sp.log(power(s)), force=True)) == 0
print("2. the log-log line through two points of A s^b is A s^b at every s   ok")

# 3. One point used unchanged: the factor, and its bound within h octaves.
factor = sp.simplify(power(s) / power(s1))
assert sp.simplify(factor - (s / s1) ** b) == 0
octaves = sp.symbols("d", real=True)  # d = log2(s / s1), |d| <= h
log2_factor = sp.simplify(sp.expand_log(sp.log(factor.subs(s, s1 * 2 ** octaves), 2), force=True))
assert sp.simplify(log2_factor - b * octaves) == 0
# |b d| <= |b| h when |d| <= h: the factor is at most 2^(|b| h).
assert sp.simplify(sp.Abs(b) * h - sp.Abs(b * h)) == 0
assert sp.simplify((2 ** (sp.Abs(b) * h)).subs({b: -1, h: 1})) == 2
print("3. one point at s1 used at s is off by (s/s1)^b, at most 2^(|b| h)   ok")

# 4. Throughput below and above the knee, under the two modes.
throughput = sp.Min(M * c * s / W, lam)
at_f = sp.simplify(throughput.subs(M, f * M_knee))
assert sp.simplify(at_f - sp.Min(f * lam, lam)) == 0
u = sp.symbols("u", positive=True)
# Below the knee, f = 1 / (1 + u) < 1: the fraction f of the peak.
assert sp.simplify(at_f.subs(f, 1 / (1 + u)) - lam / (1 + u)) == 0
# Above it, f = 1 + u > 1: the peak.
assert sp.simplify(at_f.subs(f, 1 + u) - lam) == 0
print("4. a count at f times the knee runs at min(f, 1) of the peak   ok")
