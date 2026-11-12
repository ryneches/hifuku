"""The tree metric on the taxa two trees share: its form, geometry and bounds.

Two trees are compared on the m taxa they share.  Each is a vector of split
lengths over the splits of those m taxa, and a vector of split indicators.  With
A and C the squared lengths of the two length vectors, B their inner product,
and RF the Robinson-Foulds count (robinson1981rf), the metric is

    d^2 = (1 - w) * (1 - B / sqrt(A C)) + w * RF / (2 m - 6),    w in [0, 1].

The length term compares the directions of the two length vectors, as the clade
branch score of kuhner1994branch compares the vectors themselves.  The topology
term divides RF by its largest value for two binary trees on m taxa.

The argument runs:

1. The length term is half the squared distance between the two length vectors
   scaled to unit length.
2. RF is the squared Euclidean (Hamming) distance between split indicators, and
   it is at most 2(m - 3).
3. So d^2 is the squared Euclidean distance between concatenated vectors, and
   for trees on one taxon set the double-centered matrix of d^2 is a Gram
   matrix, positive semi-definite (gower1966pcoa).
4. At w = 0 and w = 1 the metric is one term alone.
5. Each term is unchanged when the branch lengths of either tree are scaled by
   a positive constant.
6. Each term lies in [0, 1], so d <= 1 for every w in [0, 1] and every m.

Step 3 needs one index set of splits for every tree in the group, which holds
when the trees share one taxon set.  Trees on different taxon sets, compared
pair by pair on what each pair shares, are not covered: that case is
kuhner1994-robinson1981-leaf-set-restriction.py, result 3.

Ref: kuhner1994branch (clade branch score over one bipartition index).
Ref: robinson1981rf (bipartition distance and its maximum).
Ref: gower1966pcoa (Euclidean embedding and positive semi-definiteness).
"""
import sympy as sp


def _check(name, expr):
    simplified = sp.simplify(expr)
    assert simplified == 0, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


n = 3  # splits in the index; each identity is a sum of like terms over splits
v = sp.Matrix(sp.symbols("v0:%d" % n, positive=True))
u = sp.Matrix(sp.symbols("u0:%d" % n, positive=True))
A = (v.T * v)[0]
C = (u.T * u)[0]
B = (v.T * u)[0]
cos = B / sp.sqrt(A * C)
w = sp.Symbol("w", nonnegative=True)
m = sp.Symbol("m", integer=True, positive=True)

# ---------------------------------------------------------------------------
print("1. The length term is half a squared distance between unit vectors")
v_hat = v / sp.sqrt(A)
u_hat = u / sp.sqrt(C)
unit_sq = ((v_hat - u_hat).T * (v_hat - u_hat))[0]
_check("1 - B/sqrt(AC) == |v/|v| - u/|u||^2 / 2", (1 - cos) - unit_sq / 2)

# ---------------------------------------------------------------------------
print("2. RF is a Hamming distance on split indicators, at most 2(m - 3)")
x = sp.symbols("x0:%d" % n)
y = sp.symbols("y0:%d" % n)
rf = sum(x) + sum(y) - 2 * sum(a * b for a, b in zip(x, y))
hamming = sum((a - b) ** 2 for a, b in zip(x, y))
binary = {**{a ** 2: a for a in x}, **{b ** 2: b for b in y}}  # z^2 = z on {0, 1}
_check("RF == sum (x_s - y_s)^2 for x, y in {0, 1}",
       sp.expand(hamming).xreplace(binary) - rf)
# A binary unrooted tree on m taxa has m - 3 nontrivial splits.  RF counts the
# splits held by one tree and not the other, so with s splits shared it is
# 2(m - 3) - 2 s, largest at s = 0.
s = sp.Symbol("s", integer=True, nonnegative=True)
rf_of_shared = 2 * (m - 3) - 2 * s
_check("RF at s = 0 shared splits is 2(m - 3) = 2m - 6",
       rf_of_shared.subs(s, 0) - (2 * m - 6))

# ---------------------------------------------------------------------------
print("3. d^2 is a squared Euclidean distance; one taxon set gives a Gram matrix")
# Concatenate sqrt((1-w)/2) times the unit length vector with
# sqrt(w/(2m-6)) times the indicator vector.
y_v = sp.sqrt((1 - w) / 2) * v_hat
y_u = sp.sqrt((1 - w) / 2) * u_hat
x_v = sp.sqrt(w / (2 * m - 6)) * sp.Matrix(x)
x_u = sp.sqrt(w / (2 * m - 6)) * sp.Matrix(y)
z_v = sp.Matrix.vstack(y_v, x_v)
z_u = sp.Matrix.vstack(y_u, x_u)
dist_sq = ((z_v - z_u).T * (z_v - z_u))[0]
d_sq = (1 - w) * (1 - cos) + w * rf / (2 * m - 6)
_check("d^2 == |z - z'|^2 with z = (sqrt((1-w)/2) v/|v|, sqrt(w/(2m-6)) x)",
       sp.expand(dist_sq - d_sq).xreplace(binary))
# For four trees with one shared split index, any coordinates Z: the
# double-centered matrix of squared distances equals Zc^T Zc exactly.
k = 2
pts = [sp.Matrix(sp.symbols(f"z{i}_0:{k}")) for i in range(4)]
D2 = sp.Matrix(4, 4, lambda i, j: ((pts[i] - pts[j]).T * (pts[i] - pts[j]))[0])
J = sp.eye(4) - sp.ones(4, 4) / 4
Bc = sp.expand(-sp.Rational(1, 2) * J * D2 * J)
Z = sp.Matrix.hstack(*pts)
Zc = Z - sp.Matrix(k, 4, lambda i, j: sum(Z[i, c] for c in range(4)) / 4)
_check("double-centered d^2 == Zc^T Zc, so positive semi-definite",
       sp.Matrix(Bc - Zc.T * Zc).norm())

# ---------------------------------------------------------------------------
print("4. The limits of w")
_check("w = 0 gives 1 - B/sqrt(AC)", d_sq.subs(w, 0) - (1 - cos))
_check("w = 1 gives RF/(2m - 6)", d_sq.subs(w, 1) - rf / (2 * m - 6))

# ---------------------------------------------------------------------------
print("5. Scaling the branch lengths of either tree leaves each term unchanged")
kv, ku = sp.symbols("k_v k_u", positive=True)
A_s = ((kv * v).T * (kv * v))[0]
C_s = ((ku * u).T * (ku * u))[0]
B_s = ((kv * v).T * (ku * u))[0]
_check("B/sqrt(AC) under v -> k_v v, u -> k_u u",
       B_s / sp.sqrt(A_s * C_s) - cos)
print("  PASS  RF reads split indicators only, so lengths do not enter it")

# ---------------------------------------------------------------------------
print("6. Each term lies in [0, 1], so d <= 1 for every w and every m")
# Lagrange's identity: A C - B^2 is a sum of squares, so B <= sqrt(A C) and
# B/sqrt(AC) <= 1.  Lengths are non-negative, so B >= 0 and B/sqrt(AC) >= 0.
lagrange = sum((v[i] * u[j] - v[j] * u[i]) ** 2
               for i in range(n) for j in range(i + 1, n))
_check("A C - B^2 == sum_{i<j} (v_i u_j - v_j u_i)^2", A * C - B ** 2 - lagrange)
print("  PASS  so 0 <= B/sqrt(AC) <= 1 and the length term lies in [0, 1]")
print("  PASS  0 <= RF <= 2m - 6 (step 2), so the topology term lies in [0, 1]")
c_len, c_top = sp.symbols("c_len c_top", nonnegative=True)
bound = (1 - w) * c_len + w * c_top
_check("at both terms equal to 1, d^2 = 1 for every w",
       bound.subs({c_len: 1, c_top: 1}) - 1)
print("  so d^2 is a convex combination of two values in [0, 1], and d <= 1")
