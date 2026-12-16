"""Derive a correctly rounded natural logarithm of a binary64 number, by
Ziv's strategy over integer fixed-point arithmetic, and the error bound
that its rounding test uses.

The strategy
------------
Ziv (Section 2) computes an approximation Y_i of y = f(x) with a proven
bound |Y_i - y| < eps_i.  If Y_i lies farther than eps_i from the nearest
point J(Y_i) at which the rounding function jumps, then round(Y_i) =
round(y); otherwise a later stage repeats the computation at a higher
precision.  The loop ends when y is not itself a jump point.  For rounding
to nearest the jump points are the midpoints between binary64 numbers,
which are rational, and ln x is irrational for every rational x != 1
(Lindemann), so the loop ends for every finite x > 0 other than 1, where
ln x = 0 exactly.  Ziv caps the number of stages and signals an exception
at the last one; this does the same.

The equivalent test used here: with L = y~ - E and U = y~ + E bracketing
y, round(L) = round(U) implies round(y) = round(L), because rounding to
nearest is monotone (item 8).

The computation, at P fractional bits
-------------------------------------
x = f 2^k with f in [1/sqrt 2, sqrt 2), from the bits of x, exactly.
ln x = k ln 2 + ln f,  ln f = 2 atanh(s),  s = (f - 1) / (f + 1),
ln 2 = 2 atanh(1/3).

atanh(a) for 0 <= a < 1 is summed as integers, every division a floor:
    A    = floor(a 2^P),
    A2   = floor(A^2 / 2^P),
    T_0  = A,  T_(j+1) = floor(T_j A2 / 2^P),
    S    = sum over j < n of floor(T_j / (2j + 1)),  n the first j with T_j = 0.
ln f uses a = |s| and the sign of s; ln 2 uses a = 1/3.  Then
    V = 2 (sign(s) S_f + k S_2),   y 2^P in [V - E, V + E],
    E = 2 (3 n_f + 2) + 2 |k| (3 n_2 + 2).

The bound needs a <= 3 - 2 sqrt 2 for ln f (item 2) and a = 1/3 for ln 2.
P, a, n and k are free symbols; no measured value enters.

Ref: ziv1991fast (Section 2, the staged algorithm and its rounding test;
Section 6, J(q) and eps_i).
Implemented in hifuku.correctly_rounded.log and packages/exact/log.js.
"""
import sympy as sp

f, s, a, P = sp.symbols("f s a P", positive=True)
e, n, k = sp.symbols("e n k", nonnegative=True)

# 1. ln f = 2 atanh((f - 1)/(f + 1)): atanh(s) = (1/2) ln((1 + s)/(1 - s)),
#    and (1 + s)/(1 - s) is f for this s.
s_of_f = (f - 1) / (f + 1)
assert sp.simplify((1 + s_of_f) / (1 - s_of_f) - f) == 0
#    and ln 2 = 2 atanh(1/3), since (1 + 1/3)/(1 - 1/3) = 2.
third = sp.Rational(1, 3)
assert (1 + third) / (1 - third) == 2

# 2. On f in [1/sqrt 2, sqrt 2], s is increasing in f, so |s| is at most its
#    value at the ends, which are equal in magnitude: 3 - 2 sqrt 2.
assert sp.simplify(sp.diff(s_of_f, f) - 2 / (f + 1) ** 2) == 0
a_f = sp.nsimplify(sp.simplify(s_of_f.subs(f, sp.sqrt(2))))
assert sp.simplify(a_f - (3 - 2 * sp.sqrt(2))) == 0
assert sp.simplify(s_of_f.subs(f, 1 / sp.sqrt(2)) + a_f) == 0
assert a_f < third

# 3. atanh(a) = sum over j of a^(2j+1)/(2j+1): the series agrees to order 15.
series = sum(a ** (2 * j + 1) / (2 * j + 1) for j in range(8))
assert sp.simplify(sp.series(sp.atanh(a), a, 0, 17).removeO() - series) == 0

# 4. The error of A2 against a^2 2^P.  With A = a 2^P - d, d in [0, 1), and the
#    floor losing r in [0, 1):  a^2 2^P - A2 = d (2 a 2^P - d)/2^P + r < 2 a + 1.
d, r = sp.symbols("d r", nonnegative=True)
A = a * 2 ** P - d
A2 = A ** 2 / 2 ** P - r
gap = sp.expand(a ** 2 * 2 ** P - A2)
assert sp.simplify(gap - (d * (2 * a * 2 ** P - d) / 2 ** P + r)) == 0
#    d (2 a 2^P - d)/2^P <= 2 a d < 2 a for d in [0, 1), so gap < 2 a + 1.
gap_bound = 2 * a + 1

# 5. The error of T_j.  Exactly t_j = a^(2j+1) 2^P and t_(j+1) = a^2 t_j.  With
#    e_j = t_j - T_j >= 0 and T_j <= t_j, so T_j / 2^P <= a:
#      t_(j+1) - T_(j+1) <= (e_j a^2 2^P + T_j gap)/2^P + 1 <= a^2 e_j + a gap + 1.
#    The map e -> a^2 e + c has the fixed point e* = c/(1 - a^2), and e_0 < 1 <= e*,
#    so e_j <= e* for every j by induction.
c = a * gap_bound + 1
e_star = c / (1 - a ** 2)
assert sp.simplify(a ** 2 * e_star + c - e_star) == 0
assert sp.simplify(e_star - 1).subs(a, 0) == 0  # e* >= 1 from a = 0 upward
assert sp.diff(e_star, a).subs(a, sp.Rational(1, 10)) > 0

# 6. A term floor(T_j/(2j+1)) is short of t_j/(2j+1) by less than e*/(2j+1) + 1
#    <= e* + 1.  When T_n = 0, t_n <= e*, and the terms not summed add up to at
#    most t_n (1 + a^2 + a^4 + ...) = t_n/(1 - a^2) <= e*/(1 - a^2).
per_term = e_star + 1
tail = e_star / (1 - a ** 2)
for a_value, name in ((a_f, "ln f, a <= 3 - 2 sqrt 2"), (third, "ln 2, a = 1/3")):
    pt = sp.nsimplify(per_term.subs(a, a_value))
    tl = sp.nsimplify(tail.subs(a, a_value))
    # Both grow with a, so the values at the largest a bound the rest.
    assert sp.simplify(pt - 3) < 0, (name, pt)
    assert sp.simplify(tl - 2) < 0, (name, tl)
    print(f"{name}: per term {sp.N(pt, 6)} < 3, tail {sp.N(tl, 6)} < 2")
for expr in (per_term, tail):
    assert all(sp.diff(expr, a).subs(a, v) > 0 for v in (sp.Rational(1, 100), a_f, third))

# 7. The sum of n terms is short of 2^P atanh(a) by at most 3 n + 2 units, and
#    only short: every floor rounds down.  ln x = 2 (sign(s) atanh|s| + k atanh(1/3)),
#    so with the two sums' errors E_f <= 3 n_f + 2 and E_2 <= 3 n_2 + 2,
#    |y 2^P - V| <= 2 E_f + 2 |k| E_2.
n_f, n_2 = sp.symbols("n_f n_2", nonnegative=True)
E = 2 * (3 * n_f + 2) + 2 * k * (3 * n_2 + 2)
print("E =", sp.expand(E))

# 8. Rounding to nearest is monotone: L <= y <= U implies
#    round(L) <= round(y) <= round(U), so round(L) = round(U) fixes round(y).

# 9. The size of V.  For finite x > 0 in binary64, |ln x| < 745 < 2^10, so
#    |V| <= 2^10 2^P + E needs at most P + 11 bits.  JavaScript converts a
#    BigInt to a Number exactly rounded only below 2^1024, so the last stage
#    keeps P + 11 <= 1024.
largest = (2 - sp.Integer(2) ** -52) * sp.Integer(2) ** 1023
least = sp.Integer(2) ** -1074
assert sp.log(largest) < 2 ** 10
assert -sp.log(least) < 2 ** 10
print("checks passed")
