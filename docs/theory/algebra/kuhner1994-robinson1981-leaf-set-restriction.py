"""Which leaf-set restriction schemes keep the tree metric well behaved.

A marker gene is absent from some genomes, so two gene trees over one genome set
rarely hold the same taxa.  The branch score of kuhner1994branch is defined over
all bipartitions of ONE leaf set, with an absent bipartition contributing a
length of zero (their equation 1).  That fixed index set is what makes

    d^2 = (1 - w) * (1 - B / sqrt(A C)) + w * RF / (2 m - 6)

squared Euclidean (kuhner1994-robinson1981-shared-taxa-metric.py), and hifuku
relies on that: the anchor triangle embeds by the
law of cosines, the barycentric solve places a gene from three distances, and
classical scaling of the anchor graph must carry no negative eigenvalue mass
(gower1966pcoa).

Two schemes reconcile trees with different leaf sets.

  Restriction to a common set.  Cut every tree in one comparison group down to
  the taxa all of them hold, then compare.

  Pairwise restriction.  Compare each pair on the taxa that pair holds.

The three results below decide between them.

Ref: kuhner1994branch (branch score over a fixed bipartition index).
Ref: robinson1981rf (bipartition distance).
Ref: gower1966pcoa (a distance matrix embeds in Euclidean space when its
     double-centered matrix is positive semi-definite).
"""
import sympy as sp

# ---------------------------------------------------------------------------
# 1. Restriction to a fixed leaf set is a linear map on split-length vectors.
#
# A tree is a vector of split lengths.  Restricting it to a leaf set M sends
# each induced split of M the sum of the lengths of the splits that induce it,
# and drops the splits that do not bipartition M.  That is a fixed 0/1 matrix P.

n_full, n_ind = 5, 3
P = sp.Matrix([[1, 1, 0, 0, 0],      # two suppressed edges add together
               [0, 0, 1, 0, 0],
               [0, 0, 0, 1, 0]])
v = sp.Matrix(sp.symbols("v0:%d" % n_full))
u = sp.Matrix(sp.symbols("u0:%d" % n_full))

restricted = ((P * v - P * u).T * (P * v - P * u))[0]
assert sp.simplify(restricted - sum((a - b) ** 2 for a, b in zip(P * v, P * u))) == 0
print("1. restriction to a fixed set is ||P v - P u||^2, squared Euclidean  [OK]")

# ---------------------------------------------------------------------------
# 2. One shared P makes any group of trees a Euclidean configuration.
#
# This is the chart-local case: a gene and its three anchors cut to the taxa all
# four hold.  The double-centered matrix is a Gram matrix exactly, so it is
# positive semi-definite for any four trees, whatever their lengths.

pts = [sp.Matrix(sp.symbols(f"y{k}_0:{n_full}")) for k in range(4)]
D2c = sp.Matrix(4, 4, lambda i, j: sum((a - b) ** 2
                                       for a, b in zip(P * pts[i], P * pts[j])))
J4 = sp.eye(4) - sp.ones(4, 4) / 4
Bc = sp.expand(-sp.Rational(1, 2) * J4 * D2c * J4)
Y = sp.Matrix.hstack(*[P * p for p in pts])
Yc = Y - sp.Matrix(n_ind, 4, lambda i, j: sum(Y[i, k] for k in range(4)) / 4)
assert sp.simplify(Bc - Yc.T * Yc) == sp.zeros(4, 4)
print("2. one shared P gives B = Yc^T Yc exactly, so PSD by construction  [OK]")

# ---------------------------------------------------------------------------
# 3. A pair-dependent P breaks the metric axioms, not merely negative type.
#
# Four trees on two coordinates.  Each holds one coordinate, so a pair sees only
# the coordinate both hold, and sees nothing when they hold different ones.
#
#   tree 0 holds coordinate 0, value 0
#   tree 1 holds coordinate 1, value 1
#   tree 2 holds coordinate 1, value 0
#   tree 3 holds coordinate 0, value 1
#
# Pairs 0-3 and 1-2 share a coordinate and differ on it, so their distance is 1.
# Every other pair shares no coordinate, so its distance reads 0.

D2 = sp.Matrix([[0, 0, 0, 1],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [1, 0, 0, 0]])

# Identity of indiscernibles fails: trees 0 and 2 differ, yet read as distance 0.
assert D2[0, 2] == 0
# The triangle inequality fails: d(0,3) = 1 but d(0,2) + d(2,3) = 0.
assert sp.sqrt(D2[0, 3]) > sp.sqrt(D2[0, 2]) + sp.sqrt(D2[2, 3])
print("3. pair-dependent restriction breaks identity and the triangle "
      "inequality  [OK]")

J = sp.eye(4) - sp.ones(4, 4) / 4
B = sp.nsimplify(-sp.Rational(1, 2) * J * D2 * J)
eigs = {sp.nsimplify(k): m for k, m in B.eigenvals().items()}
assert any(e < 0 for e in eigs), eigs
print(f"   its double-centered matrix has eigenvalues {sorted(eigs, key=float)}, "
      f"so it is not of negative type either")

# ---------------------------------------------------------------------------
# 4. Normalizing by the overlap does not repair it.
#
# Scaling each pair by any positive factor that depends only on that pair leaves
# the zero distances at zero, so both failures above survive unchanged.

c = sp.symbols("c0:4", positive=True)          # one factor per broken pair
D2n = sp.Matrix(4, 4, lambda i, j: D2[i, j] * (c[i] * c[j] if i != j else 1))
assert D2n[0, 2] == 0
print("4. any positive per-pair scaling keeps the zero distances at zero, so "
      "normalization cannot repair it  [OK]")
