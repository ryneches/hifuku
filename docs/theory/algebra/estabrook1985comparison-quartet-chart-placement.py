"""Which quartets place a tree on a chart, and how far one interchange moves it.

The chart solves a tree's position from its squared quartet distances s_j^2 to
three anchors, by linear trilateration (anchor_triangle.barycentric).  This
script derives four facts that decide which quartets a walker needs and how
large one move is.

  1. The planar position depends only on s_2^2 - s_1^2 and s_3^2 - s_1^2.  A
     shift added to all three squared distances moves the tree off the plane
     and leaves its position unchanged.
  2. A quartet on which the three anchors have one distribution adds the same
     term to all three squared distances of every tree, so it contributes
     nothing to any position.  A quartet on which the anchors have one type and
     different lengths contributes at most sqrt(JSD between the anchors) times a
     bounded factor.
  3. The distance on any fixed subset of quartets is again a metric with a
     Hilbert embedding.  If every squared distance changes by one factor, the
     barycentric coordinates do not change.
  4. An interchange across an edge with subtrees of a, b, c and e leaves
     changes the type of exactly a b c e quartets, and the central path of each
     is that edge.  Against an anchor, each one adds -D, 0 or +D to the squared
     distance, and D goes to 0 with the length of the edge.  The changed share
     of all quartets runs from (m - 3)/C(m, 4) to about 3/32.  A uniform sample
     of N quartets from a set of Q, K of them changed, misses every changed
     quartet with probability C(Q - K, N)/C(Q, N) <= (1 - K/Q)^N.

Fact 4 shows that one interchange has no single step: the step depends on where
the edge is and how long it is.  Which step the niche cell resolves is a
declared choice, not derived here.

Ref: estabrook1985comparison (quartet types; the quartets an interchange changes).
Ref: endres2003metric (sqrt(JSD) is a metric, so it obeys the triangle inequality).
The quartet distance and its embedding are derived in
endres2003metric-lin1991divergence-quartet-jsd.py, and the tree-scaled x in
endres2003metric-tavare1986-quartet-scale-and-rate.py.
"""
import sympy as sp

# ---------------------------------------------------------------------------
# 1. The position depends only on differences of squared distances.
#
# anchor_triangle.barycentric:  2 (P_j - P_1) . X = |P_j|^2 - |P_1|^2
#                                                   - (s_j^2 - s_1^2),  j = 2, 3.
X, Y, shift = sp.symbols("X Y t", real=True)
p = sp.symbols("p1x p1y p2x p2y p3x p3y", real=True)
P = [sp.Matrix([p[0], p[1]]), sp.Matrix([p[2], p[3]]), sp.Matrix([p[4], p[5]])]
s1, s2, s3 = sp.symbols("s1 s2 s3", positive=True)


def solve_position(sq):
    eqs = []
    for j in (1, 2):
        lhs = 2 * (P[j] - P[0]).dot(sp.Matrix([X, Y]))
        rhs = P[j].dot(P[j]) - P[0].dot(P[0]) - (sq[j] - sq[0])
        eqs.append(sp.Eq(lhs, rhs))
    return sp.solve(eqs, [X, Y], dict=True)[0]


base = solve_position([s1 ** 2, s2 ** 2, s3 ** 2])
shifted = solve_position([s1 ** 2 + shift, s2 ** 2 + shift, s3 ** 2 + shift])
assert all(sp.simplify(base[v] - shifted[v]) == 0 for v in (X, Y))
print("1. A shift added to all three squared distances leaves the planar "
      "position unchanged  [OK]")

# ---------------------------------------------------------------------------
# 2. Which quartets contribute.
#
# s_j^2 = (1/N) sum_q J_q(T, A_j).  The term of quartet q in s_j^2 - s_1^2 is
# J_q(T, A_j) - J_q(T, A_1).  When A_j and A_1 have one distribution on q,
# the two terms are one number, for every tree T.
#
# Otherwise write a = J_q(T, A_j), b = J_q(T, A_1), c = J_q(A_j, A_1).  The
# triangle inequality of sqrt(J) gives |sqrt(a) - sqrt(b)| <= sqrt(c), and
#     a - b = (sqrt(a) - sqrt(b)) (sqrt(a) + sqrt(b)),
# so |a - b| <= sqrt(c) (sqrt(a) + sqrt(b)) <= 2 sqrt(c), since J <= 1 bit.
a, b, c = sp.symbols("a b c", positive=True)
assert sp.expand((sp.sqrt(a) - sp.sqrt(b)) * (sp.sqrt(a) + sp.sqrt(b)) - (a - b)) == 0
print("2. Anchors with one distribution on a quartet: no contribution to any "
      "position.  Otherwise |term| <= sqrt(J(A_j, A_1)) (sqrt a + sqrt b) "
      "<= 2 sqrt(J(A_j, A_1))  [OK]")

# ---------------------------------------------------------------------------
# 3. A subset of quartets, and a common factor.
#
# On a fixed subset D, d_D^2 = (1/|D|) sum_{q in D} J_q is a positive sum over
# a fixed index set, so the arguments of the full distance apply unchanged.
#
# If every squared distance (tree to anchor and anchor to anchor) is
# multiplied by k, the anchor triangle scales by sqrt(k).  The position then
# scales by sqrt(k), and the barycentric coordinates do not change.
k = sp.Symbol("k", positive=True)
d12, d13, d23 = sp.symbols("d12 d13 d23", positive=True)


def triangle(d12_, d13_, d23_):
    x3 = (d12_ ** 2 + d13_ ** 2 - d23_ ** 2) / (2 * d12_)
    return [sp.Matrix([0, 0]), sp.Matrix([d12_, 0]),
            sp.Matrix([x3, sp.sqrt(d13_ ** 2 - x3 ** 2)])]


def barycentric(tri, sq):
    eqs = []
    for j in (1, 2):
        lhs = 2 * (tri[j] - tri[0]).dot(sp.Matrix([X, Y]))
        rhs = tri[j].dot(tri[j]) - tri[0].dot(tri[0]) - (sq[j] - sq[0])
        eqs.append(sp.Eq(lhs, rhs))
    pos = sp.solve(eqs, [X, Y], dict=True)[0]
    M = sp.Matrix([[tri[0][0] - tri[2][0], tri[1][0] - tri[2][0]],
                   [tri[0][1] - tri[2][1], tri[1][1] - tri[2][1]]])
    return M.inv() * (sp.Matrix([pos[X], pos[Y]]) - tri[2])


lam = barycentric(triangle(d12, d13, d23), [s1 ** 2, s2 ** 2, s3 ** 2])
lam_k = barycentric(triangle(sp.sqrt(k) * d12, sp.sqrt(k) * d13, sp.sqrt(k) * d23),
                    [k * s1 ** 2, k * s2 ** 2, k * s3 ** 2])
assert sp.simplify(lam - lam_k) == sp.zeros(2, 1)
print("3. Multiplying every squared distance by k leaves the barycentric "
      "coordinates unchanged  [OK]")

# ---------------------------------------------------------------------------
# 4. One interchange.
#
# The interchange across the edge above node u moves one child subtree of u to
# the other side.  With the four subtrees around the edge of sizes a, b, c, e,
# the quartets that take one leaf from each change type from ab|ce to ac|be
# (test_quartet.test_nni_changes_exactly_the_quartets_across_its_edge checks
# this by enumeration).  Each one's central path is the edge itself.
#
# Against an anchor of type t_A, the tree's type changes from t to t'.  The
# JSD is unchanged by a permutation of the three types, so
#     t_A = t:          the term rises by D = J(diff) - J(same)
#     t_A = t':         the term falls by D
#     t_A = the third:  the term does not change.
m = sp.Symbol("m", positive=True, integer=True)
q_all = sp.binomial(m, 4)
x_e, x_a = sp.symbols("x_e x_A", positive=True)


def dist(x, slot):
    f = 1 - sp.Rational(2, 3) * sp.exp(-x)
    g = (1 - f) / 2
    return [f if i == slot else g for i in range(3)]


def jsd(pv, qv):
    def h(v):
        return -sum(t * sp.log(t) for t in v)
    return h([(u + w) / 2 for u, w in zip(pv, qv)]) - (h(pv) + h(qv)) / 2


third_before = jsd(dist(x_e, 0), dist(x_a, 2))
third_after = jsd(dist(x_e, 1), dist(x_a, 2))
assert sp.simplify(third_before - third_after) == 0
D = jsd(dist(x_e, 1), dist(x_a, 0)) - jsd(dist(x_e, 0), dist(x_a, 0))
assert sp.simplify(D.subs(x_e, 0)) == 0
print("4. The changed quartets add -D, 0 or +D against an anchor; D = 0 when "
      "the edge has length zero  [OK]")

# The changed share abce / C(m, 4) with a + b + c + e = m.  Its smallest value
# has three single leaves, (m - 3) / C(m, 4).  Its largest, by the inequality
# of arithmetic and geometric means, is at equal parts, (m/4)^4 / C(m, 4).
smallest = (m - 3) / q_all
largest = (m / 4) ** 4 / q_all
assert sp.limit(sp.expand_func(largest), m, sp.oo) == sp.Rational(3, 32)
ratio = sp.simplify(sp.expand_func(largest / smallest))
assert sp.simplify(ratio - m ** 4 / (256 * (m - 3))) == 0
print(f"   changed share runs from (m-3)/C(m,4) to (m/4)^4/C(m,4) -> 3/32; "
      f"their ratio is m^4/(256 (m - 3))  [OK]")

# Missing every changed quartet.  N quartets drawn without replacement from Q,
# K of them changed: P = C(Q-K, N)/C(Q, N) = prod_{i<N} (Q-K-i)/(Q-i), and each
# factor is at most (Q-K)/Q.
Qn, Kn, Nn = 40, 7, 9
exact = sp.binomial(Qn - Kn, Nn) / sp.binomial(Qn, Nn)
product = sp.prod([sp.Rational(Qn - Kn - i, Qn - i) for i in range(Nn)])
assert exact == product
assert all(sp.Rational(Qn - Kn - i, Qn - i) <= sp.Rational(Qn - Kn, Qn) for i in range(Nn))
assert exact <= sp.Rational(Qn - Kn, Qn) ** Nn
i_, Q_, K_ = sp.symbols("i Q K", positive=True)
# (Q-K-i)/(Q-i) <= (Q-K)/Q  <=>  Q (Q-K-i) <= (Q-K)(Q-i)  <=>  0 <= K i.
assert sp.expand((Q_ - K_) * (Q_ - i_) - Q_ * (Q_ - K_ - i_)) == K_ * i_
print("   P(no changed quartet in the sample) = C(Q-K,N)/C(Q,N) <= (1 - K/Q)^N  [OK]")
