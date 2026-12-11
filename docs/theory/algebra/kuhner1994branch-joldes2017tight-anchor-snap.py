"""Derive the threshold at which a tree reads as one of the chart's anchors.

The question
------------
A walker that holds an anchor tree is at squared distance zero from that
anchor in exact arithmetic.  Each engine forms the length term 1 - cos, with
cos = B / sqrt(A C), from its own sums, so the computed term is a small
number of either sign.  The vertex rule (barycentric_from_squared and the
device placements) needs a zero.  The snap reads the length term as zero
when the topology term is zero (rf = 0) and 1 - cos is at most a threshold
tau(n), where n is the split count of the restricted trees.  The threshold
must hold every engine's computed 1 - cos for a walker that is the anchor.

The setting
-----------
The walker's split lengths l_i are float32 values: an edge, or the sum of two
float32 edges at the root, which a float-float addition forms exactly.  The
anchor's table holds its float64 split lengths rounded to float32 (r_i), and
its sum C = sum r_i^2, formed in float64 from those float32 values
(metric.splits.build_split_ref).  For a walker that is the anchor, an edge
split has l_i = r_i, both the float32 value of one float64 length, and the
root split differs by the rounding of the stored sum, so r_i = l_i (1 + d_i)
with |d_i| <= e = 2 u32.  The device forms A = sum l_i^2 and B = sum l_i r_i
in float-float, with relative errors alpha and beta at most gamma_n(u_f); C
is a float64 sum, split into float-float, with kappa <= gamma_n(v) + s; and
cos = B rsqrt(A) rsqrt(C), with rsqrt within rho and two products within u_f
each.  So the exact value is cos(l, r), the cosine of two vectors.

The argument
------------
1. The exact cosine of the walker and the anchor.  For x != 0 and y,
   |x/|x| - y/|y|| <= |x - y| / |x| + ||y| - |x|| / |x| <= 2 |x - y| / |x|,
   by the triangle inequality, and |x/|x| - y/|y||^2 = 2 (1 - cos(x, y)).
   With |y_i - x_i| <= e |x_i|, |x - y| <= e |x|, so 1 - cos <= 2 e^2.
   The identity is checked below.
2. The computed cosine.  cos^ = cos F, with F at least
   F_lo = (1 - beta)(1 - rho)^2 (1 - u_f)^2 / sqrt((1 + alpha)(1 + kappa)),
   since cos^ is monotone in each factor.  With cos <= 1 and F_lo <= 1,
   1 - cos^ <= (1 - cos) + (1 - F_lo).
3. A linear bound.  For x, y >= 0, 1 - (1 - x) / sqrt(1 + y) <= x + y / 2,
   checked below, and a product of factors (1 - x_i) has 1 - prod <= sum x_i.
   So 1 - F_lo <= beta + 2 rho + 2 u_f + (alpha + kappa) / 2, and with
   gamma_n(u) <= n u / (1 - N u) for n <= N,

       1 - cos^ <= tau(n) = c0 + c1 n,
       c0 = 2 e^2 + 2 rho + 2 u_f + s / 2,
       c1 = (3/2) u_f / (1 - N u_f) + (1/2) v / (1 - N v).

   The CUDA and host engines form the same sums in float64, whose rounding is
   below the float-float terms, so tau(n) holds them too.

No measured number enters.  u32, u_f, v, rho, s and N are free symbols; the
code evaluates them (hifuku.precision.anchor_snap).

Ref: kuhner1994branch (the branch score); higham2002accuracy (Lemma 3.1,
gamma_n); joldes2017tight (the float-float bounds).
"""
import sympy as sp

# 1. |x/|x| - y/|y||^2 = 2 (1 - cos(x, y)), for vectors of three components.
x = sp.Matrix(sp.symbols("x1:4", real=True))
y = sp.Matrix(sp.symbols("y1:4", real=True))
nx, ny = sp.sqrt(x.dot(x)), sp.sqrt(y.dot(y))
diff = x / nx - y / ny
cos = x.dot(y) / (nx * ny)
assert sp.simplify(diff.dot(diff) - 2 * (1 - cos)) == 0
e = sp.symbols("e", positive=True)
# |x/|x| - y/|y|| <= 2 e gives 1 - cos = |.|^2 / 2 <= 2 e^2.
print("1. 1 - cos(x, y) <= (2 e)^2 / 2 =", sp.expand((2 * e) ** 2 / 2))

# 2. 1 - cos^ <= (1 - cos) + (1 - F_lo) for cos <= 1 and F_lo <= 1.
c, F = sp.symbols("c F", positive=True)
# 1 - c F - ((1 - c) + (1 - F)) = -(1 - c)(1 - F) <= 0.
assert sp.expand((1 - c * F) - ((1 - c) + (1 - F)) + (1 - c) * (1 - F)) == 0
print("2. 1 - c F = (1 - c) + (1 - F) - (1 - c)(1 - F)")

# 3. 1 - (1 - x) / sqrt(1 + y) <= x + y / 2 for x, y >= 0.
xs, ys = sp.symbols("x y", nonnegative=True)
lhs = 1 - (1 - xs) / sp.sqrt(1 + ys)
# At x = 0: 1 - 1/sqrt(1 + y) <= y / 2, since sqrt(1 + y) >= 1 and
# (1 + y/2) sqrt(1 + y) >= 1.  Its derivative in x is 1 / sqrt(1 + y) <= 1.
assert sp.diff(lhs, xs) == 1 / sp.sqrt(1 + ys)
g = (1 + ys / 2) ** 2 * (1 + ys) - 1
assert all(coef >= 0 for coef in sp.Poly(sp.expand(g), ys).coeffs())
print("3. 1 - (1 - x)/sqrt(1 + y) <= x + y/2")

# The linear threshold.
u32, uf, v, rho, s, N, n = sp.symbols("u32 u_f v rho s N n", positive=True)
gamma = lambda k, u: k * u / (1 - N * u)  # noqa: E731 - gamma_k for k <= N
alpha, beta, kappa = gamma(n, uf), gamma(n, uf), gamma(n, v) + s
one_minus_F = beta + 2 * rho + 2 * uf + (alpha + kappa) / 2
tau = 2 * (2 * u32) ** 2 + one_minus_F
c0 = sp.expand(tau.subs(n, 0))
c1 = sp.Rational(3, 2) * uf / (1 - N * uf) + v / (2 * (1 - N * v))
assert sp.simplify(c0 - (8 * u32**2 + 2 * rho + 2 * uf + s / 2)) == 0
assert sp.simplify(tau - (c0 + c1 * n)) == 0
print("   tau(n) = c0 + c1 n")
print("   c0 =", c0)
print("   c1 =", c1)
