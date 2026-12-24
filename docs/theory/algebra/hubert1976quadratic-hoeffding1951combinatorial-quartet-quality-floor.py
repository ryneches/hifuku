"""A floor for the quality of the quartet metric, from the shared-taxa variance.

The quality of a pair of trees is q = 1 - d^2 / E0, with d^2 the shape term
of the quartet distance and E0 its plug-in baseline for unrelated trees
(endres2003metric-lin1991divergence-quartet-quality-baseline.py).  The null
hypothesis "the trees are unrelated" is modeled as a uniform random
relabeling sigma of the m taxa of the second tree, on a fixed sample Q of N
quartets.  A floor q_min is a value that the quality of an unrelated pair
exceeds with probability at most delta.

The spread of d^2 under the relabeling comes mostly from the quartets that
share taxa, because one relabeling moves all of them together.  This script
derives the variance of the part of d^2 that comes from pairs of taxa, and
two floors from it.

  1. A relabeling of one taxon leaves the type that is read back uniform.
     So the term of d^2 for single taxa holds no type part.
  2. For a quartet q with the pair {a, b} sent to {a', b'} and the other
     taxa uniform, the expected divergence is
         B(x1, x2) - (3/2) Delta(x1, x2) p1 p2,
     with Delta = J_diff - J_same, p = P - 1/3, and P = 1 when the tree pairs
     the two taxa in the quartet.  Delta = 0 when x1 = 0 or x2 = 0, so an
     unresolved quartet can take p = 0.
  3. The type part of the pair term of d^2 is a sum of quadratic assignment
     statistics, T(sigma) = -(3/4) sum_r lambda_r Gamma(A_r, C_r), with
     Gamma(A, C) = sum_{u != v} A(u, v) C(sigma u, sigma v).  Each A_r and
     C_r is symmetric, with zero diagonal and zero row sums.
  4. For such matrices, E[Gamma] = 0 (hubert1976quadratic Eq. (1)) and
     var Gamma = 2 S_A S_C / (m (m - 3)) (Eq. (3) under zero row sums).  The
     cross moment
         E[Gamma(A1, C1) Gamma(A2, C2)] = 2 <A1, A2> <C1, C2> / (m (m - 3))
     is not in the paper.  It is checked over every relabeling at n = 5 and
     n = 6.
  5. So Var T = (9/8) tr(Delta' M1 Delta M2) / (m (m - 3)), with M_i the Gram
     matrix of the pair histograms of tree i.
  6. With b = E0 - E[d^2] and V = Var d^2, Cantelli's inequality gives
     q_min = b / E0 + sqrt((1 - delta)/delta) sqrt(V) / E0.  A normal
     approximation gives the same with z_(1-delta) in place of the square
     root.

V = V_pair + V_quartet + R.  V_pair is Var T of section 5.  V_quartet is the
variance of the mean of N independent divergences, one for each quartet,
with the moments of the plug-in baseline.  This variance over the second
tree for each quartet of the first tree differs from the variance with the
trees exchanged; the floor uses the larger of the two, so that it does not
depend on the order of the trees.  R is not derived.  It holds:

  - R_length: the parts of the single-taxon and pair terms that come from
    lengths only, through B;
  - R_high: the terms for three and four taxa, and the covariances between
    terms of different order, which are not zero under a relabeling;
  - R_scale: the change of the second tree's mean quartet length s under the
    relabeling of a sample that is not every quartet;
  - R_plugin: C_r estimated from the sample in place of every quartet.

b, the offset of the mean, is not derived.  E0 is the plug-in mean: it
pairs each sampled quartet with the sampled quartets of the other tree.
Under the relabeling, the image of a quartet is uniform over all C(m, 4)
quartets, not over the sample, and the mean quartet length s of the second
tree changes with the relabeling.  So E[d^2] = E0 holds only when the sample
is every quartet.  The floor uses the declared value b = 0.

delta, the level of the floor, is a declared choice, not a derived value.

The normal approximation is not derived.  hoeffding1951combinatorial
Theorem 3 gives asymptotic normality for a linear statistic
S = sum_i c(i, Y_i), under condition (12): max d^2(i, j) divided by the mean
of d^2(i, j) goes to 0.  It does not cover the quadratic statistic Gamma.
The paper names Daniels's extension to sum_{i,j} a(i, j) b(Y_i, Y_j), and
does not prove it.  hubert1976quadratic (p. 201) calls the normal
approximation for Gamma "the most optimistic approach", reports that it is
often fair at moderate n, and gives Cantelli's inequality as the
conservative bound.  So the normal floor is an assumption that the study
tests.

Ref: hubert1976quadratic (p. 199 Eq. (1) and (2), p. 200 Eq. (3): mean and
     variance of Gamma under all n! relabelings; p. 201: the normal
     approximation and Cantelli's inequality).
Ref: hoeffding1951combinatorial (Theorems 2 and 3, Eq. (8) to (12)).
Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence in bits).
"""
import itertools
import random
from fractions import Fraction

import sympy as sp

LN2 = sp.log(2)

# ---------------------------------------------------------------------------
# 1. One taxon.  Quartet q = (a, b, c, d) with a sent to a'.  The other three
# taxa go to the other three taxa of the image u in one of 3! bijections,
# each with probability 1/6.  The type of q is the partner of a in the first
# tree; the type that is read back is the preimage of the partner of a' in
# the second tree.  For each pair of types the read-back type matches in 2
# of the 6 bijections.
for partner1 in range(3):
    for partner2 in range(3):
        match = sum(1 for perm in itertools.permutations(range(3))
                    if perm[partner1] == partner2)
        assert match == 2
print("1. one taxon fixed: the read-back type matches with probability 1/3 "
      "for every pair of types, so the single-taxon term has no type part  [OK]")

# ---------------------------------------------------------------------------
# 2. One pair.  q = (a, b, c, d), a -> a', b -> b', and (c, d) -> (c', d') in
# one of 2 bijections.  P1 = 1 when the first tree pairs a with b, P2 = 1
# when the second tree pairs a' with b'.  The expected divergence is
#   P1 P2: J_same; P1 (1 - P2) or (1 - P1) P2: J_diff;
#   (1 - P1)(1 - P2): (J_same + J_diff)/2,
# because then each of the two other types is read back in one bijection.
Js, Jd = sp.symbols("J_same J_diff", nonnegative=True)
Bk = (Js + 2 * Jd) / 3
Dk = Jd - Js
# Enumeration: types 0 = ab|cd, 1 = ac|bd, 2 = ad|bc.  In the second tree,
# type t of u on (a', b', c', d'); with bijection pi of (c, d), type t of u
# reads back as type t when pi is the identity, and as 3 - t for t in {1, 2}
# when pi swaps c and d.
for t1 in range(3):
    for t2 in range(3):
        values = []
        for swap in (False, True):
            back = t2 if (not swap or t2 == 0) else 3 - t2
            values.append(Js if back == t1 else Jd)
        mean = sum(values) / 2
        p1 = (1 if t1 == 0 else 0) - sp.Rational(1, 3)
        p2 = (1 if t2 == 0 else 0) - sp.Rational(1, 3)
        assert sp.simplify(mean - (Bk - sp.Rational(3, 2) * Dk * p1 * p2)) == 0
print("2. one pair fixed: E[J] = B - (3/2) Delta p1 p2, Delta = J_diff - J_same, "
      "p = P - 1/3 (all 9 pairs of types)  [OK]")


def f(v):
    return 1 - sp.Rational(2, 3) * sp.exp(-v)


def dist(v, tau):
    return [f(v) if k == tau else (1 - f(v)) / 2 for k in range(3)]


def h_bits(p):
    return -sum(pk * sp.log(pk) for pk in p) / LN2


def jsd(p, q):
    m_ = [(a + b) / 2 for a, b in zip(p, q)]
    return h_bits(m_) - (h_bits(p) + h_bits(q)) / 2


x1, x2 = sp.symbols("x1 x2", nonnegative=True)
delta_x = jsd(dist(x1, 0), dist(x2, 1)) - jsd(dist(x1, 0), dist(x2, 0))
assert sp.simplify(sp.expand_log(delta_x.subs(x1, 0), force=True)) == 0
assert sp.simplify(sp.expand_log(delta_x.subs(x2, 0), force=True)) == 0
print("   Delta(0, x2) = Delta(x1, 0) = 0: an unresolved quartet can take p = 0  [OK]")

# In a resolved quartet that holds a, the first tree pairs a with one of the
# other three taxa, so sum_b p(a, b) = 2/3 - 1/3 - 1/3 = 0.  So each matrix
# A(a, b) = sum over quartets that hold a and b of w(q) p_q(a, b) has zero row
# sums for any weight w, and an unresolved quartet adds 0.
assert sp.Rational(2, 3) - 2 * sp.Rational(1, 3) == 0
print("   sum_b p_q(a, b) = 0 in each resolved quartet: zero row sums for any "
      "weight  [OK]")

# ---------------------------------------------------------------------------
# 3. The pair term of d^2.  The type part of the pair projection of J_q for
# the pair {a, b} of q is -(3/2) p1_q(ab) mean_{u > {sa, sb}} Delta(x1_q, x2_u)
# p2_u(sa, sb).  Write Delta(x1, x2) = sum_r lambda_r phi_r(x1) psi_r(x2) on
# the finite set of values (a factorization exists, for example the singular
# value decomposition).  The mean over the sample of the sum over the six
# pairs of each quartet is
#     T = -(3/2) sum_r lambda_r sum_{a<b} At_r(a, b) C_r(sa, sb)
#       = -(3/4) sum_r lambda_r Gamma(At_r, C_r),
#     At_r(a, b) = (1/N) sum_{q in Q, q > {a,b}} phi_r(x1_q) p1_q(a, b),
#     C_r(a', b') = mean over the quartets u > {a', b'} of psi_r(x2_u) p2_u.
# On every quartet, At_r = (C(m-2,2)/C(m,4)) (the mean over the quartets that
# hold a and b), and C(m-2,2)/C(m,4) = 12/(m (m-1)).
m = sp.Symbol("m", positive=True, integer=True)
ratio = sp.expand_func(sp.binomial(m - 2, 2) / sp.binomial(m, 4))
assert sp.simplify(ratio - 12 / (m * (m - 1))) == 0
print("3. C(m-2,2)/C(m,4) = 12/(m(m-1))  [OK]")
print("   T = -(3/4) sum_r lambda_r Gamma(At_r, C_r) is argued in the comment "
      "from 2; it is not checked here")

# ---------------------------------------------------------------------------
# 4. hubert1976quadratic Eq. (3), for symmetric Q and C with zero diagonal:
#   var Gamma = -[1/(n(n-1))]^2 D1 + [2/(n(n-1))] D2
#               + [4/(n(n-1)(n-2))] D3 + [1/(n(n-1)(n-2)(n-3))] D4,
# D1 = (sum q)^2 (sum C)^2, D2 = (sum q^2)(sum C^2),
# D3 = {sum_u[(sum_v q)^2 - sum_v q^2]}{sum_r[(sum_s C)^2 - sum_s C^2]},
# D4 = [(sum q)^2 - 4 sum_u (sum_v q)^2 + 2 sum q^2] x (the same for C).
# With zero row sums: sum q = 0, (sum_v q) = 0, so D1 = 0, D3 = S_Q S_C and
# D4 = (2 S_Q)(2 S_C), with S = sum of squares.  Eq. (1) gives E Gamma = 0.
n, SQ, SC = sp.symbols("n S_Q S_C", positive=True)
D1, D2, D3, D4 = 0, SQ * SC, (-SQ) * (-SC), (2 * SQ) * (2 * SC)
var_hs = (-(1 / (n * (n - 1))) ** 2 * D1 + 2 / (n * (n - 1)) * D2
          + 4 / (n * (n - 1) * (n - 2)) * D3
          + 1 / (n * (n - 1) * (n - 2) * (n - 3)) * D4)
assert sp.simplify(var_hs - 2 * SQ * SC / (n * (n - 3))) == 0
print("4. Hubert-Schultz Eq. (3) with zero row sums: var Gamma = 2 S_Q S_C / "
      "(n (n - 3))  [OK]")


# The bilinear form, checked by enumeration of every relabeling at n = 5 and
# n = 6 with exact rational matrices.  A symmetric matrix with zero diagonal
# and zero row sums is a sum of patterns +1 at (i,j), (k,l) and -1 at (i,k),
# (j,l), mirrored, for distinct i, j, k, l.
def zero_row_sum_matrix(size, rng):
    a = [[Fraction(0)] * size for _ in range(size)]
    for _ in range(4):
        i, j, k, l = rng.sample(range(size), 4)
        w = Fraction(rng.randint(-5, 5), rng.randint(1, 4))
        for (r, s, sign) in ((i, j, 1), (k, l, 1), (i, k, -1), (j, l, -1)):
            a[r][s] += sign * w
            a[s][r] += sign * w
    return a


def inner(a, b):
    return sum(a[i][j] * b[i][j] for i in range(len(a)) for j in range(len(a)))


def gamma(a, c, perm):
    size = len(a)
    return sum(a[u][v] * c[perm[u]][perm[v]]
               for u in range(size) for v in range(size) if u != v)


rng = random.Random(7)
for size in (5, 6):
    a1, a2, c1, c2 = (zero_row_sum_matrix(size, rng) for _ in range(4))
    assert all(sum(row) == 0 for mat in (a1, a2, c1, c2) for row in mat)
    perms = list(itertools.permutations(range(size)))
    g1 = [gamma(a1, c1, p) for p in perms]
    g2 = [gamma(a2, c2, p) for p in perms]
    assert sum(g1) == 0 and sum(g2) == 0
    cross = sum(u * v for u, v in zip(g1, g2)) / len(perms)
    assert cross == 2 * inner(a1, a2) * inner(c1, c2) / (size * (size - 3))
print("   E[Gamma(A1,C1) Gamma(A2,C2)] = 2 <A1,A2> <C1,C2> / (n (n-3)), "
      "checked over all relabelings at n = 5 and 6  [OK]")

# ---------------------------------------------------------------------------
# 5. Var T.  By 4,
#   Var T = (9/16) (2/(m(m-3))) sum_{r,s} lambda_r lambda_s <At_r, At_s> <C_r, C_s>.
# Group the quartets by their value of x into bins f.  With
# h1_ab(f) = (1/N) sum over the quartets of bin f that hold a and b of p1_q(a, b),
# and h2 the same for C, the double sum is tr(Delta' M1 Delta M2), with
# M1(f, f') = sum_{a != b} h1_ab(f) h1_ab(f') and Delta(f1, f2) the value at
# the bins.  This is exact when each bin holds one value of x.
# A check of the trace identity with exact random matrices:
F1, F2, P = 3, 4, 5
rng = random.Random(11)
H1 = sp.Matrix(P, F1, lambda i, j: sp.Rational(rng.randint(-4, 4), 3))
H2 = sp.Matrix(P, F2, lambda i, j: sp.Rational(rng.randint(-4, 4), 5))
Dm = sp.Matrix(F1, F2, lambda i, j: sp.Rational(rng.randint(0, 6), 7))
# Delta as a sum of rank-one terms e_f1 e_f2' Delta(f1, f2): lambda_r phi_r psi_r.
lhs = 0
terms = [(Dm[i, j], i, j) for i in range(F1) for j in range(F2)]
for (lr, i, j) in terms:
    for (ls, k, l) in terms:
        lhs += lr * ls * (H1[:, i].dot(H1[:, k])) * (H2[:, j].dot(H2[:, l]))
rhs = (Dm.T * (H1.T * H1) * Dm * (H2.T * H2)).trace()
assert sp.simplify(lhs - rhs) == 0
var_T = sp.Rational(9, 16) * 2 / (m * (m - 3)) * sp.Symbol("tr")
assert sp.simplify(var_T - sp.Rational(9, 8) * sp.Symbol("tr") / (m * (m - 3))) == 0
print("5. Var T = (9/8) tr(Delta' M1 Delta M2) / (m (m - 3))  [OK]")

# In the limit of long lengths, Delta = 1, and on every quartet
# At = (12/(m(m-1))) beta with beta(a, b) = alpha(a, b) - 1/3, alpha the share
# of the quartets that hold a and b in which the tree pairs them.  Then
# Var T = (9/8) (12/(m(m-1)))^2 S_b1 S_b2 / (m (m-3))
#       = 162 S_b1 S_b2 / (m^3 (m-1)^2 (m-3)).
Sb1, Sb2 = sp.symbols("S_b1 S_b2", positive=True)
long_limit = sp.Rational(9, 8) * (12 / (m * (m - 1))) ** 2 * Sb1 * Sb2 / (m * (m - 3))
assert sp.simplify(long_limit - 162 * Sb1 * Sb2 / (m ** 3 * (m - 1) ** 2 * (m - 3))) == 0
print("   long lengths: Var T = 162 S_b1 S_b2 / (m^3 (m-1)^2 (m-3))  [OK]")

# ---------------------------------------------------------------------------
# 6. The floors.  An unrelated pair passes a floor q_min when
# 1 - d^2/E0 >= q_min, that is when E0 - d^2 >= q_min E0.  Write
# E0 - d^2 = b + (E[d^2] - d^2), with b = E0 - E[d^2] the offset of the
# mean (not derived), and Var d^2 = V.  If P(E[d^2] - d^2 >= t) <= delta,
# then q_min = (b + t)/E0 has P(pass) <= delta.
#
# Cantelli (hubert1976quadratic p. 201).  From Markov's inequality, for
# t > 0 and any c >= 0, P(X - mu >= t) <= E[(X - mu + c)^2]/(t + c)^2
# = (V + c^2)/(t + c)^2, whose least value over c is V/(V + t^2) at
# c = V/t.  Setting V/(V + t^2) = delta gives t = sqrt(V (1 - delta)/delta).
V, t, c, dl = sp.symbols("V t c delta", positive=True)
bound = (V + c ** 2) / (t + c) ** 2
c_best = sp.solve(sp.diff(bound, c), c)
assert c_best == [V / t]
assert sp.simplify(bound.subs(c, V / t) - V / (V + t ** 2)) == 0
t_c = sp.solve(sp.Eq(V / (V + t ** 2), dl), t)
assert len(t_c) == 1 and sp.simplify(t_c[0] - sp.sqrt(V * (1 - dl) / dl)) == 0
E0 = sp.Symbol("E0", positive=True)
b = sp.Symbol("b", real=True)          # not derived; the floor uses b = 0
d2 = sp.Symbol("d2", real=True)
q_cantelli = (b + t_c[0]) / E0
assert sp.simplify(((1 - d2 / E0) - q_cantelli) * E0 - ((E0 - b - d2) - t_c[0])) == 0
print("6. Cantelli: q_min = b/E0 + sqrt((1 - delta)/delta) sqrt(V)/E0; "
      "b = E0 - E[d^2] is not derived  [OK]")

# Normal approximation: the same with z = sqrt(2) erfinv(1 - 2 delta), the
# (1 - delta) quantile of the standard normal, in place of sqrt((1-delta)/delta).
z = sp.sqrt(2) * sp.erfinv(1 - 2 * dl)
Phi = (1 + sp.erf(z / sp.sqrt(2))) / 2
assert sp.simplify(Phi - (1 - dl)) == 0
q_normal = (b + z * sp.sqrt(V)) / E0
ratio_cn = sp.simplify((q_cantelli.subs(b, 0)) / q_normal.subs(b, 0))
assert ratio_cn.free_symbols == {dl}
print("   normal: q_min = b/E0 + z_(1-delta) sqrt(V)/E0; at b = 0 the ratio of "
      "the two floors depends on delta only  [OK]")

# V = V_pair + V_quartet + R, with R the free symbol of the parts not derived.
R_length, R_high, R_scale, R_plugin = sp.symbols("R_length R_high R_scale R_plugin")
V_pair, V_quartet = sp.symbols("V_pair V_quartet", nonnegative=True)
V_total = V_pair + V_quartet + R_length + R_high + R_scale + R_plugin
assert {R_length, R_high, R_scale, R_plugin} <= V_total.free_symbols
print("   V = V_pair + V_quartet + R; R (length, higher order, scale, plug-in) is "
      "not derived  [OK]")
