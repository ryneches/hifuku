"""Which distinct trees the quartet distance puts at distance zero.

A metric gives distance zero only to identical objects.  A pseudometric obeys
the other axioms (symmetry, the triangle inequality) but can give distance
zero to distinct objects.  It is a metric on the classes of objects that it
cannot separate.  This script derives which trees the quartet distance of
endres2003metric-lin1991divergence-quartet-jsd.py cannot separate.

Notation.  A tree T on n taxa has n leaf edges of lengths l_i and n - 3
internal edges.  A quartet q has a central length c_q and a pendant length
p_q (estabrook1985comparison).  On a sample Q of N quartets,

    s_T = (1/N) sum_q (c_q + p_q),        x_q = k c_q / s_T,

and the shape distance is zero exactly when the two trees have the same type
and the same x_q on every quartet of Q (f is strictly increasing, and the
Jensen-Shannon divergence is zero only for equal distributions).

Results:

  1. Leaf edges enter the x_q only through s_T, and there through the
     weighted total sum_i (n_i / N) l_i, with n_i the number of quartets of Q
     that contain leaf i.  So x_q does not change when every edge is
     multiplied by one factor, or when the leaf edges change with their
     weighted total held.  More generally, x_q does not change when every
     internal edge is multiplied by lambda and the leaf edges change so that
     s_T is multiplied by lambda.  On the exhaustive sample every n_i is
     equal, and the weighted total is proportional to the plain sum.
  2. On the exhaustive sample, the map from the 2n - 3 edge lengths of one
     topology to the vector of x_q has rank n - 3.  So around every tree
     there is a family of dimension n of trees with the same x_q: the shape
     term sees the internal edges relative to s_T and nothing else.
  3. The rate term H^2 is zero exactly when s_T1 = s_T2.  It separates a
     global rescaling, and it does not separate a change of the leaf edges
     with s_T held.
  4. An interchange across an internal edge e, with subtrees A, B | C, D of
     sizes nA, nB, nC, nD and every edge length held, changes the type of
     the nA nB nC nD quartets with one leaf in each subtree.  It also moves
     e out of or into the central path of every quartet with two leaves in
     A u B or two in A u C but not both, and of no other quartet.  A sample
     that misses every quartet of changed type therefore still separates
     the two trees through c_q, unless the length of e is zero, where the two
     trees are one tree.  For the smallest interchange, with three subtrees
     of one leaf, the quartets that see the change through c_q outnumber
     those of changed type by a factor that grows linearly in m.
  5. The axioms of a metric hold on the classes of trees with equal types
     and equal x_q on Q.  On trees, the quartet distance is a pseudometric,
     on every sample, the exhaustive one included.

Ref: estabrook1985comparison (quartets, their types, the inherited subtrees,
     p. 196).
Ref: endres2003metric (Theorem 1: sqrt(JSD) is a metric on distributions, so
     zero only for equal distributions).
Ref: hellinger1909begrundung (the Hellinger distance of the rate term).
"""
import itertools

import sympy as sp

k = sp.Symbol("k", positive=True)


# ---------------------------------------------------------------------------
# A tree as an edge list, with symbolic lengths.  The type of a quartet
# {a, b, c, d} is ab|cd when the paths a-b and c-d share no edge
# (estabrook1985comparison p. 196).  For that type the central length is
# (d_ac + d_bd - d_ab - d_cd) / 2, and the total length of the quartet tree
# is (d_ab + d_cd + d_ac + d_bd + d_ad + d_bc - c) / 3: the six leaf-to-leaf
# distances count each pendant edge three times and the central path four
# times.

def path_edges(edges, u, v):
    """The edges on the path from u to v, as a set of edge indices."""
    adj = {}
    for i, (a, b) in enumerate(edges):
        adj.setdefault(a, []).append((b, i))
        adj.setdefault(b, []).append((a, i))
    stack, seen = [(u, frozenset())], {u}
    while stack:
        node, used = stack.pop()
        if node == v:
            return used
        for nxt, i in adj[node]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, used | {i}))
    raise ValueError("no path")


def quartet_column(edges, lengths, q):
    """Type, central length and total length of quartet q."""
    def dist(u, v):
        return sum(lengths[i] for i in path_edges(edges, u, v))
    a, b, c, d = q
    for (p1, p2), (p3, p4) in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
        if not path_edges(edges, p1, p2) & path_edges(edges, p3, p4):
            central = (dist(p1, p3) + dist(p2, p4) - dist(p1, p2) - dist(p3, p4)) / 2
            six = sum(dist(u, v) for u, v in itertools.combinations(q, 2))
            return ((p1, p2), sp.expand(central), sp.expand((six - central) / 3))
    raise ValueError("no type")


# ---------------------------------------------------------------------------
# 1. The five-taxon tree 1,2 | 3 | 4,5 with internal edges e1, e2.

l = sp.symbols("l1:6", positive=True)
e1, e2 = sp.symbols("e1 e2", positive=True)
edges5 = [(1, "u"), (2, "u"), ("u", "v"), (3, "v"), ("v", "w"), (4, "w"), (5, "w")]
len5 = [l[0], l[1], e1, l[2], e2, l[3], l[4]]
quartets5 = list(itertools.combinations([1, 2, 3, 4, 5], 4))
cols5 = [quartet_column(edges5, len5, q) for q in quartets5]
N5 = len(quartets5)
s5 = sp.expand(sum(t for _, _, t in cols5) / N5)

# Each leaf edge enters s_T with weight n_i / N, and every central length is a
# sum of internal edges only.
for i, li in enumerate(l):
    n_i = sum(1 for q in quartets5 if i + 1 in q)
    assert sp.diff(s5, li) == sp.Rational(n_i, N5)
assert all(not (c.free_symbols & set(l)) for _, c, _ in cols5)
x5 = [k * c / s5 for _, c, _ in cols5]

# (i) a global rescaling.
g = sp.Symbol("g", positive=True)
scale_all = {li: g * li for li in l} | {e1: g * e1, e2: g * e2}
assert all(sp.simplify(x.subs(scale_all, simultaneous=True) - x) == 0 for x in x5)

# (ii) internal edges times lambda, leaf edges changed with s_T times lambda.
# Here: shift length h between leaves 1 and 2 (equal weights), and choose the
# change of leaf 3 that makes s_T exactly lambda s_T.
lam, h, t3 = sp.symbols("lambda h t3", positive=True)
change = {l[0]: l[0] + h, l[1]: l[1] - h, l[2]: t3, e1: lam * e1, e2: lam * e2}
s_new = s5.subs(change, simultaneous=True)
t3_val = sp.solve(sp.Eq(s_new, lam * s5), t3)[0]
change[l[2]] = t3_val
assert sp.simplify(s5.subs(change, simultaneous=True) - lam * s5) == 0
assert all(sp.simplify(x.subs(change, simultaneous=True) - x) == 0 for x in x5)
print("1. leaf edges enter x_q only through s_T, with weights n_i/N; x_q is "
      "unchanged by a global rescaling and by leaf changes that scale s_T "
      "with the internal edges  [OK]")


# ---------------------------------------------------------------------------
# 2. Rank n - 3 on the exhaustive sample.
#
# x_q depends on the edge lengths only through e / s_T, which has n - 3
# entries, so the rank is at most n - 3.  It is at least n - 3: every internal
# edge is the whole central path of some quartet (one leaf from each of the
# four subtrees around it), so the c_q determine the internal edges, and a
# change of e / s_T changes some x_q.  The check below computes the rank of
# the Jacobian for n = 5, 6, 7 on a caterpillar.  The rank of a matrix of
# rational functions equals its rank at a generic point; the evaluation point
# (reciprocals of distinct primes) is a generic point, not a measurement.

def caterpillar(n):
    edges, lengths, syms = [], [], []
    spine = [f"v{j}" for j in range(n - 2)]
    for j in range(n - 3):
        s = sp.Symbol(f"e{j}", positive=True)
        edges.append((spine[j], spine[j + 1]))
        lengths.append(s)
        syms.append(s)
    attach = [spine[0], spine[0]] + spine[1:-1] + [spine[-1], spine[-1]]
    for i, node in enumerate(attach):
        s = sp.Symbol(f"l{i}", positive=True)
        edges.append((i, node))
        lengths.append(s)
        syms.append(s)
    return edges, lengths, syms


for n in (5, 6, 7):
    edges, lengths, syms = caterpillar(n)
    assert len(syms) == 2 * n - 3
    qs = list(itertools.combinations(range(n), 4))
    cols = [quartet_column(edges, lengths, q) for q in qs]
    s_T = sum(t for _, _, t in cols) / len(qs)
    x = sp.Matrix([c / s_T for _, c, _ in cols])
    J = x.jacobian(syms)
    point = {s: sp.Rational(1, p) for s, p in zip(syms, sp.primerange(2, 200))}
    rank = J.subs(point).rank()
    assert rank == n - 3, (n, rank)
print("2. on the exhaustive sample the x_q have rank n - 3 in the 2n - 3 edge "
      "lengths (n = 5, 6, 7); the unseen family has dimension n  [OK]")


# ---------------------------------------------------------------------------
# 3. The rate term separates s_T and nothing else.

s1, s2 = sp.symbols("s1 s2", positive=True)
H2 = 1 - 2 * sp.sqrt(s1 * s2) / (s1 + s2)
assert sp.simplify(H2 - (sp.sqrt(s1) - sp.sqrt(s2)) ** 2 / (s1 + s2)) == 0
# zero exactly when sqrt(s1) = sqrt(s2), so when s1 = s2: a leaf change with
# s_T held (result 1, lambda = 1) leaves H^2 = 0; a rescaling by g != 1 does not.
assert sp.simplify(H2.subs(s2, g * s1) - (1 - 2 * sp.sqrt(g) / (1 + g))) == 0
assert sp.simplify(H2.subs(s2, s1)) == 0
print("3. H^2 = (sqrt(s1) - sqrt(s2))^2 / (s1 + s2): zero iff s1 = s2, so it "
      "separates a rescaling and not a leaf change with s_T held  [OK]")


# ---------------------------------------------------------------------------
# 4. An interchange that the sample misses.
#
# Edge e joins subtrees A, B on one side and C, D on the other.  The
# interchange swaps B and C, and every edge keeps its length.  An edge inside
# a subtree, or on its stem, splits the taxa as before, so it lies on the same
# central and pendant paths as before.  Only e changes: it separates
# A u B | C u D before and A u C | B u D after.  For a quartet with kA, kB, kC,
# kD leaves in the four subtrees, e is on the central path when it splits the
# quartet two and two, so before when kA + kB = 2 and after when kA + kC = 2.
# It is on the quartet tree at all when it splits the quartet, so before when
# 1 <= kA + kB <= 3 and after when 1 <= kA + kC <= 3.  The type changes only
# when all four k are 1.

le = sp.Symbol("l_e", nonnegative=True)
nA, nB, nC, nD = sp.symbols("n_A n_B n_C n_D", positive=True, integer=True)
compositions = [kk for kk in itertools.product(range(5), repeat=4) if sum(kk) == 4]


def count(kk):
    return sp.Mul(*[sp.binomial(nx, kx) for nx, kx in zip((nA, nB, nC, nD), kk)])


changed_type = [kk for kk in compositions if kk == (1, 1, 1, 1)]
central_moves = [kk for kk in compositions
                 if kk != (1, 1, 1, 1) and ((kk[0] + kk[1] == 2) != (kk[0] + kk[2] == 2))]

# Check the rule on a tree with subtrees A = {a1, a2}, B = {b1},
# C = {c1, c2}, D = {d1, d2}, every edge a free symbol, before and after the
# interchange, over all 35 quartets.  The quartet columns are computed from
# the paths, independently of the rule.
side = {"a1": 0, "a2": 0, "b1": 1, "c1": 2, "c2": 2, "d1": 3, "d2": 3}
inner = [("a1", "pA"), ("a2", "pA"), ("pA", "X"), ("c1", "pC"), ("c2", "pC"),
         ("d1", "pD"), ("d2", "pD"), ("pD", "Y"), ("X", "Y")]
before_edges = inner + [("b1", "X"), ("pC", "Y")]
after_edges = inner + [("b1", "Y"), ("pC", "X")]
# One symbol per edge.  A stem keeps its symbol when the interchange moves it
# from one end of e to the other.
stem = {"pA": "A", "b1": "B", "pC": "C", "pD": "D"}
edge_sym = {}
for u, v in before_edges + after_edges:
    if (u, v) == ("X", "Y"):
        edge_sym[(u, v)] = le
    elif v in ("X", "Y"):
        edge_sym[(u, v)] = sp.Symbol(f"stem_{stem[u]}", positive=True)
    else:
        edge_sym[(u, v)] = sp.Symbol(f"leaf_{u}", positive=True)
assert len(set(edge_sym[e] for e in before_edges)) == len(before_edges)
for kq in itertools.combinations(sorted(side), 4):
    t0, c0, tot0 = quartet_column(before_edges, [edge_sym[e] for e in before_edges], kq)
    t1, c1, tot1 = quartet_column(after_edges, [edge_sym[e] for e in after_edges], kq)
    kk = tuple(sum(1 for x in kq if side[x] == s) for s in range(4))
    pairs = lambda t: frozenset(map(frozenset, (t, set(kq) - set(t))))
    assert (pairs(t0) != pairs(t1)) == (kk == (1, 1, 1, 1))
    if kk == (1, 1, 1, 1):
        continue
    expected_dc = le * ((kk[0] + kk[2] == 2) - (kk[0] + kk[1] == 2))
    assert sp.simplify(c1 - c0 - expected_dc) == 0
    assert (kk in central_moves) == (expected_dc != 0)
    # e lies on the quartet tree when it splits the quartet: the total length
    # changes by le times the change of that indicator.
    on0 = 1 <= kk[0] + kk[1] <= 3
    on1 = 1 <= kk[0] + kk[2] <= 3
    assert sp.simplify(tot1 - tot0 - le * (on1 - on0)) == 0

# The change of s_T does not cancel the change of c_q.  Let the sample miss
# every changed type, and hold a quartet whose central path does not contain
# e (c unchanged, c > 0) and a quartet whose central path gains e.  Equal x on
# the first needs s' = s, and then equal x on the second needs l_e = 0.
c_u, c_m, s_, s2_ = sp.symbols("c_u c_m s s_new", positive=True)
sol = sp.solve([sp.Eq(k * c_u / s_, k * c_u / s2_),
                sp.Eq(k * c_m / s_, k * (c_m + le) / s2_)], [s2_, le], dict=True)
assert sol == [{s2_: s_, le: 0}]

K_type = sp.expand_func(sum(count(kk) for kk in changed_type))
K_central = sp.expand_func(sum(count(kk) for kk in central_moves))
assert sp.simplify(K_type - nA * nB * nC * nD) == 0

# The smallest interchange: three subtrees of one leaf, nD = m - 3.
m = sp.Symbol("m", positive=True, integer=True)
smallest = {nA: 1, nB: 1, nC: 1, nD: m - 3}
K_type_s = sp.simplify(K_type.subs(smallest))
K_central_s = sp.factor(sp.expand_func(K_central.subs(smallest)))
assert sp.simplify(K_type_s - (m - 3)) == 0
assert sp.simplify(sp.expand_func(K_central_s - 2 * sp.binomial(m - 3, 2))) == 0
ratio = sp.simplify(sp.expand_func(K_central_s / K_type_s))
assert sp.simplify(ratio - (m - 4)) == 0
print("4. an interchange with lengths held changes the type of nA nB nC nD "
      "quartets and moves e on or off the central path of the quartets with "
      "kA+kB = 2 xor kA+kC = 2; at length 0 the trees are equal; for the "
      f"smallest interchange those number {sp.factor(sp.expand_func(K_central_s))}, "
      f"(m - 4) times the changed types  [OK]")


# ---------------------------------------------------------------------------
# 5. The classes on which the axioms of a metric hold.
#
# d_shape(T1, T2) = sqrt((1/N) sum_q JSD(pi_1(q), pi_2(q))) is the Euclidean
# norm of a vector of metrics on distributions (endres2003metric), so it is
# symmetric and obeys the triangle inequality on trees.  It is zero exactly
# when pi_1(q) = pi_2(q) for every q in Q, and pi is a one-to-one function of
# (type, x_q) for x_q > 0 (f is strictly increasing) and the uniform
# distribution at x_q = 0.  Results 1 and 2 give distinct trees in one class.
fx = sp.Symbol("x", nonnegative=True)
f = 1 - sp.Rational(2, 3) * sp.exp(-fx)
assert sp.simplify(sp.diff(f, fx) - sp.Rational(2, 3) * sp.exp(-fx)) == 0
assert f.subs(fx, 0) == sp.Rational(1, 3)
print("5. the axioms hold on classes of equal type and x_q on Q; on trees the "
      "distance is a pseudometric on every sample  [OK]")
