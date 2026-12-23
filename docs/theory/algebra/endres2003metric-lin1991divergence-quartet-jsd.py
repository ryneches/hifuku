"""The quartet Jensen-Shannon distance between two trees.

Each tree gives each sampled quartet q a distribution over its three branching
types (tavare1986-quartet-resolution.py):

    pi(x, tau)[tau] = f(x),  pi(x, tau)[other two] = (1 - f(x)) / 2,
    f(x) = 1 - (2/3) exp(-x),

with tau the type the tree asserts and x = c * L the expected substitution count
on the central path.  For two trees and a fixed sample of N quartets,

    JSD_q = H((P + Q) / 2) - (H(P) + H(Q)) / 2,   in bits     (lin1991divergence 4.1)
    d^2   = (1/N) * sum_q JSD_q.

This script derives:

  1. d(T, T) = 0, and JSD_q lies in [0, 1].
  2. The limit of long central paths.  JSD_q is 0 for quartets of the same type,
     1 for quartets of different types, and a constant kappa when one tree
     resolves the quartet and the other does not.  In the classes s, d, r1, r2,
     u of estabrook1985comparison (p. 197), d^2 = (d + kappa (r1 + r2)) / Q.
  3. Continuity.  At x = 0 the distribution does not depend on tau, so the type
     can change only where it has no effect.
  4. The geometry near the unresolved quartet.  To second order, JSD_q is a
     multiple of |x1 v1 - x2 v2|^2 with unit vectors v at 120 degrees, one for
     each type.  Near the star, one quartet is three rays in a plane.
  5. d is a metric on the quartet distributions of a fixed sample, by the proof
     of endres2003metric applied to the concatenated components.
  6. The expected JSD_q when the second tree's type is unrelated to the first,
     which is the baseline for the quality score.
  7. d on a fixed sample embeds isometrically in Hilbert space, so any number
     of trees has a Euclidean configuration with these distances.

Ref: fuglede2004jensenshannon (the kernel K on non-negative reals is negative
     definite; sqrt(JSD) embeds isometrically in Hilbert space).
Ref: lin1991divergence (Jensen-Shannon divergence, Eq. 4.1; bounded by 1 bit,
     Section IV).
Ref: endres2003metric (D^2 = 2 JSD; Lemma 2 and Theorem 1, the triangle
     inequality by components and Minkowski; Eq. 7, the chi-square limit).
Ref: estabrook1985comparison (classes s, d, r1, r2, u, p. 197).
"""
import itertools

import sympy as sp

x, x1, x2, eps = sp.symbols("x x1 x2 epsilon", nonnegative=True)
LN2 = sp.log(2)


def f(v):
    return 1 - sp.Rational(2, 3) * sp.exp(-v)


def dist(v, tau):
    """The distribution of one quartet: f on type tau, the rest split evenly."""
    return [f(v) if k == tau else (1 - f(v)) / 2 for k in range(3)]


def H(p):
    """Shannon entropy in bits.  0 log 0 = 0."""
    return -sum(sp.Piecewise((0, sp.Eq(pk, 0)), (pk * sp.log(pk) / LN2, True))
                if not (isinstance(pk, sp.Number) and pk == 0) else 0
                for pk in p)


def jsd(p, q):
    m = [(a + b) / 2 for a, b in zip(p, q)]
    return H(m) - (H(p) + H(q)) / 2


def h_pos(p):
    """Shannon entropy in bits, for entries known to be positive."""
    return -sum(pk * sp.log(pk) for pk in p) / LN2


def jsd_pos(p, q):
    """JSD for positive entries, in a form that series and simplify accept."""
    m = [(a + b) / 2 for a, b in zip(p, q)]
    return h_pos(m) - (h_pos(p) + h_pos(q)) / 2


# ---------------------------------------------------------------------------
# 1. Zero on identical trees.

for tau in range(3):
    assert sp.simplify(jsd(dist(x, tau), dist(x, tau))) == 0
print("1. JSD_q(T, T) = 0 for every type and length  [OK]")

# ---------------------------------------------------------------------------
# 2. The limit of long central paths.

onehot = [sp.Integer(1), sp.Integer(0), sp.Integer(0)]
other = [sp.Integer(0), sp.Integer(1), sp.Integer(0)]
uniform = [sp.Rational(1, 3)] * 3
for k in range(3):
    assert sp.limit(dist(x, 0)[k], x, sp.oo) == onehot[k]
    assert dist(sp.Integer(0), 0)[k] == uniform[k]

same = sp.nsimplify(sp.simplify(jsd(onehot, onehot)))
diff = sp.nsimplify(sp.simplify(jsd(onehot, other)))
kappa = sp.simplify(jsd(onehot, uniform))
# The midpoint is (2/3, 1/6, 1/6), with entropy log2 3 - 1/3.  The one-hot
# distribution has entropy 0 and the uniform one log2 3.
kappa_closed = sp.log(3) / (2 * LN2) - sp.Rational(1, 3)
assert same == 0 and diff == 1
assert sp.simplify(kappa - kappa_closed) == 0
assert 0 < float(kappa) < 1
print(f"2. limits: same type 0, different type 1, resolved against unresolved "
      f"kappa = (1/2) log2 3 - 1/3 = {float(kappa):.6f}  [OK]")

s, d_, r1, r2, u_ = sp.symbols("s d r1 r2 u", nonnegative=True)
Qn = s + d_ + r1 + r2 + u_
d2_limit = (s * same + d_ * diff + (r1 + r2) * kappa + u_ * 0) / Qn
assert sp.simplify(d2_limit - (d_ + kappa * (r1 + r2)) / Qn) == 0
print("   d^2 = (d + kappa (r1 + r2)) / Q in the classes of "
      "estabrook1985comparison; with both trees resolved, d^2 = d / Q  [OK]")

# ---------------------------------------------------------------------------
# 3. Continuity at zero central length.

for t1, t2 in itertools.permutations(range(3), 2):
    assert all(sp.simplify(a - b) == 0
               for a, b in zip(dist(sp.Integer(0), t1), dist(sp.Integer(0), t2)))
print("3. at x = 0 the distribution is uniform for every type, so a change of "
      "type at zero central length leaves JSD_q unchanged  [OK]")

# ---------------------------------------------------------------------------
# 4. Geometry near the star.
#
# Scale both lengths by eps and expand to second order.  endres2003metric Eq. 7
# gives D^2 ~ chi^2 / 4 in nats, and JSD = D^2 / 2, so JSD ~ chi^2 / (8 ln 2)
# in bits.  The leading terms show the angle between the types.

def second_order(t1, t2):
    # Near the star every entry is positive.
    expr = jsd_pos(dist(eps * x1, t1), dist(eps * x2, t2))
    series = sp.series(expr, eps, 0, 3).removeO()
    return sp.simplify(sp.expand_log(series, force=True) / eps ** 2)


same_local = second_order(0, 0)
diff_local = second_order(0, 1)
c0 = sp.simplify(same_local / (x1 - x2) ** 2)
assert sp.simplify(sp.diff(c0, x1)) == 0 and sp.simplify(sp.diff(c0, x2)) == 0
assert sp.simplify(diff_local - c0 * (x1 ** 2 + x2 ** 2 + x1 * x2)) == 0
# |x1 v1 - x2 v2|^2 with |v| = 1 and v1.v2 = cos(theta):
theta = sp.Symbol("theta")
law = x1 ** 2 + x2 ** 2 - 2 * x1 * x2 * sp.cos(theta)
assert sp.simplify(law.subs(theta, 2 * sp.pi / 3) - (x1 ** 2 + x2 ** 2 + x1 * x2)) == 0
assert sp.simplify(law.subs(theta, 0) - (x1 - x2) ** 2) == 0
# The coefficient from endres2003metric Eq. 7.  To first order the distribution
# moves by x w_tau, with w_tau = 2/3 on type tau and -1/3 on the others, so
# chi^2 = 3 |x1 w - x2 w'|^2, |w|^2 = 2/3, and JSD = chi^2 / (8 ln 2).
w = [sp.Rational(2, 3), -sp.Rational(1, 3), -sp.Rational(1, 3)]
chi2_same = 3 * sum(((x1 - x2) * wk) ** 2 for wk in w)
assert sp.simplify(chi2_same / (8 * LN2) - same_local) == 0
assert sp.simplify(c0 - 1 / (4 * LN2)) == 0
print(f"4. near the star: JSD_q ~ {sp.simplify(c0)} * eps^2 * |x1 v1 - x2 v2|^2, "
      "same type at angle 0, different types at 120 degrees  [OK]")

# ---------------------------------------------------------------------------
# 5. The metric property.
#
# endres2003metric Definition 1: L(p, q) = p ln(2p/(p+q)) + q ln(2q/(p+q)) for
# p, q >= 0, and Lemma 2: sqrt(L(p,q)) <= sqrt(L(p,r)) + sqrt(L(r,q)).  The
# lemma holds for non-negative numbers, not only for probabilities.  Minkowski's
# inequality then makes sqrt(sum over any index set of L) a metric on vectors of
# non-negative numbers.  JSD_q is a fixed multiple of the sum of L over the
# three types, so d^2 is a fixed multiple of the sum of L over all 3 N entries.

p_, q_ = sp.symbols("p q", positive=True)


def Lfun(a, b):
    return a * sp.log(2 * a / (a + b)) + b * sp.log(2 * b / (a + b))


# Per component, L(p, q) = p ln p + q ln q - 2 m ln m with m = (p + q) / 2.
# Summed over the three types, the right side is 2 ln 2 times JSD_q in bits,
# by the definition of JSD.  No normalization of p or q is used.
m_ = (p_ + q_) / 2
per_component = Lfun(p_, q_) - (p_ * sp.log(p_) + q_ * sp.log(q_) - 2 * m_ * sp.log(m_))
assert sp.simplify(sp.expand_log(per_component, force=True)) == 0
P3 = sp.symbols("P0:3", positive=True)
Q3 = sp.symbols("Q0:3", positive=True)
lhs = jsd_pos(list(P3), list(Q3)) * 2 * LN2
rhs = sum(a * sp.log(a) + b * sp.log(b) - (a + b) * sp.log((a + b) / 2)
          for a, b in zip(P3, Q3))
assert sp.simplify(sp.expand_log(lhs - rhs, force=True)) == 0
print("5. JSD_q = sum_k L(P_k, Q_k) / (2 ln 2), so d^2 = (1/(2 N ln 2)) * "
      "sum over all 3N entries of L: a multiple of the squared metric of "
      "endres2003metric on the concatenated entries  [OK]")

# The lemma itself is proved in endres2003metric.  As a check of the
# transcription, test it on a grid of exact rationals.
grid = [sp.Rational(k, 7) for k in range(1, 15)]
for a, b, r in itertools.product(grid, repeat=3):
    lhs_n = sp.sqrt(Lfun(a, b))
    rhs_n = sp.sqrt(Lfun(a, r)) + sp.sqrt(Lfun(r, b))
    assert float(lhs_n) <= float(rhs_n) + 1e-12
print(f"   Lemma 2 holds on all {len(grid) ** 3} grid triples  [OK]")

# ---------------------------------------------------------------------------
# 6. The baseline for unrelated trees.
#
# Hold both central lengths, and let the second tree's type be uniform and
# independent of the first.  Then one type in three agrees.

# At finite lengths every entry is positive, so the positive form applies.
E_unrelated = (jsd_pos(dist(x1, 0), dist(x2, 0))
               + 2 * jsd_pos(dist(x1, 0), dist(x2, 1))) / 3
assert sp.simplify(E_unrelated.subs({x1: 0, x2: 0})) == 0
assert sp.simplify(sp.expand_log(
    E_unrelated.subs(x2, 0) - jsd_pos(dist(x1, 0), uniform), force=True)) == 0
big = sp.Symbol("big", positive=True)
lim = sp.limit(E_unrelated.subs({x1: big, x2: big}), big, sp.oo)
assert sp.simplify(lim - sp.Rational(2, 3)) == 0
print("6. E[JSD_q | unrelated] = (JSD_same + 2 JSD_diff) / 3: 0 for two "
      "unresolved quartets, JSD(pi(x1), uniform) against one unresolved "
      "quartet, 2/3 for long central paths  [OK]")

# ---------------------------------------------------------------------------
# 7. Hilbert space embedding.
#
# fuglede2004jensenshannon work with K(x, y) = (x/2) ln(2x/(x+y))
# + (y/2) ln(2y/(x+y)) on non-negative reals.  Their theorem: K is negative
# definite and 1-homogeneous, and (R+, sqrt(K)) embeds isometrically in a
# Hilbert space.  K is half the L of endres2003metric, so by section 5
#
#     d^2 = (1 / (N ln 2)) * sum over all 3N entries of K.
#
# A sum of negative definite kernels with positive weights is negative
# definite: for weights c with sum(c) = 0, each term of
# sum_ij c_i c_j sum_k K_k(i, j) is at most zero.  By Schoenberg's theorem, a
# metric whose square is a negative definite kernel embeds isometrically in a
# Hilbert space.  The embedding of the sum is the direct sum of the embeddings
# of the entries.

def Kfun(a, b):
    return a / 2 * sp.log(2 * a / (a + b)) + b / 2 * sp.log(2 * b / (a + b))


assert sp.simplify(sp.expand_log(Kfun(p_, q_) - Lfun(p_, q_) / 2, force=True)) == 0
tt = sp.Symbol("t", positive=True)
assert sp.simplify(sp.expand_log(Kfun(tt * p_, tt * q_) - tt * Kfun(p_, q_),
                                 force=True)) == 0

c_ = sp.symbols("c0:3")
K1 = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"k{min(i, j)}{max(i, j)}"))
K2 = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"m{min(i, j)}{max(i, j)}"))
cv = sp.Matrix(c_)
form_sum = (cv.T * (K1 + K2) * cv)[0]
assert sp.expand(form_sum - (cv.T * K1 * cv)[0] - (cv.T * K2 * cv)[0]) == 0

# A check of the transcription, not a proof: on exact rational points, the
# double-centered matrix of K is positive semi-definite.
pts_k = [sp.Rational(k, 5) for k in (1, 2, 3, 5, 8, 13)]
Km = sp.Matrix(len(pts_k), len(pts_k), lambda i, j: Kfun(pts_k[i], pts_k[j])
               if i != j else 0)
n_k = len(pts_k)
Jk = sp.eye(n_k) - sp.ones(n_k, n_k) / n_k
Bk = (-Jk * Km * Jk / 2).evalf(30)
assert min(float(e) for e in Bk.eigenvals(multiple=True)) > -1e-20
print("7. K = L / 2 is 1-homogeneous; d^2 is a positive sum of K over a fixed "
      "index set, so it is negative definite and d embeds in Hilbert space "
      "(fuglede2004jensenshannon, Schoenberg)  [OK]")
