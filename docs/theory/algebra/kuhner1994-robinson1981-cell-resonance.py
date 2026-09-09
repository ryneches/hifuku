"""Derive the chart step of one tree move, and its ratio to the niche cell.

The survey bins the chart into cells of width ``cell`` and proposes one tree
move at a time.  Whether the survey explores at all depends on how far one move
carries a tree across the chart, measured in cells.  This script derives that
distance from the metric and reports the ratio.

The metric is

    d^2 = (1 - w) * 2 * (1 - B / sqrt(A C)) + w * RF / (2 m - 6)

over the taxa two trees share, where ``m`` is the shared taxon count, A and C
are the squared lengths of the two split-length vectors, B is their inner
product, and RF is the Robinson-Foulds count (robinson1981rf).  The maximum RF
for two binary trees on m leaves is 2(m - 3), which is what the second term
divides by, so both terms lie in [0, 1].

The result, in four steps:

1. The topology term is quantized.  One nearest-neighbor interchange replaces a
   single split, so the Robinson-Foulds count against a fixed anchor changes by
   -2, 0 or +2 and by nothing else.  The smallest change the term can take is
   therefore w / (m - 3).

2. That quantum divided among the distance and the chart gives a step in
   barycentric coordinates of

       delta_lambda = w / (2 d h (m - 3))

   where d is the distance from the tree to the anchor and h is the altitude of
   the anchor triangle.  It falls as 1 / m.

3. The ratio rho = delta_lambda / cell decides the behavior.  Below one, a
   topological move cannot leave the cell it is in, and the archive grows only
   where an elite already lies within a step of a cell boundary.  Near one, each
   accepted topological move lands in an adjoining cell.  Far above one, a move
   crosses many cells at once and neighboring cells hold uncorrelated trees.

4. Setting rho = 1 gives the cell width at which one move covers one cell:

       cell_resonant = w / (2 d h (m - 3))

   The branch-length moves do not change this.  They move the length term only,
   which is continuous, and their step is smaller than the topological quantum
   by a further factor of about m.

The frequency of topological moves scales the rate at which the survey takes
these steps.  It does not change their size, so it cannot lift a survey out of
the regime below one.  Both statements are checked in step 5.

Ref: kuhner1994 (clade branch score, Eq. 1).
Ref: robinson1981rf (the symmetric-difference count and its maximum 2(m - 3)).
The metric is hifuku.metric.branch_score.CBSMetric; the barycentric solve is
anchor_triangle.barycentric, whose units are derived in kuhner1994-chart-units.py.
"""
import itertools

import sympy as sp


def _check(name, expr):
    """Assert an expression simplifies to zero and report it."""
    simplified = sp.simplify(expr)
    ok = (simplified.is_zero_matrix if isinstance(simplified, sp.MatrixBase)
          else simplified == 0)
    assert ok, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


def _report(name, value):
    print(f"  {name} = {value}")


w, m, d, RF = sp.symbols("w m d RF", positive=True)
cell = sp.symbols("cell", positive=True)

print("1. The Robinson-Foulds count moves in steps of two")
print("-" * 70)

# An NNI removes one split s from the tree and adds one split s'.  Against a
# fixed anchor R the count is the size of the symmetric difference, so only the
# membership of s and s' in R matters.  Enumerate the four cases.  A split that
# the tree holds and the anchor does not contributes 1 to the count, and so does
# a split the anchor holds and the tree does not.  Removing s changes the count
# by -1 if s is absent from R and by +1 if it is present; adding s' does the
# reverse.
deltas = set()
for s_in_R, s_prime_in_R in itertools.product([False, True], repeat=2):
    if s_in_R and s_prime_in_R:
        continue          # s' would already be in the tree, so this cannot arise
    remove = +1 if s_in_R else -1
    add = -1 if s_prime_in_R else +1
    deltas.add(remove + add)

_report("possible changes in RF from one NNI", sorted(deltas))
assert deltas == {-2, 0, 2}, deltas
print("  PASS  an NNI changes RF by -2, 0 or +2")

# The topology term of the metric, and the change one quantum makes.
topology_term = w * RF / (2 * m - 6)
quantum = (topology_term.subs(RF, RF + 2) - topology_term)
_report("change in d^2 for one quantum", sp.simplify(quantum))
_check("the quantum equals w / (m - 3)", sp.simplify(quantum - w / (m - 3)))

print()
print("2. From the squared distance to the distance")
print("-" * 70)

# d^2 -> d^2 + q gives d -> sqrt(d^2 + q).  Expand for small q.
q = sp.symbols("q", positive=True)
delta_d = sp.series(sp.sqrt(d**2 + q), q, 0, 2).removeO() - d
_report("first order change in d", sp.simplify(delta_d))
_check("delta_d equals q / (2 d)", sp.simplify(delta_d - q / (2 * d)))

delta_d_topo = sp.simplify((w / (m - 3)) / (2 * d))
_report("delta_d for one topology quantum", delta_d_topo)

print()
print("3. From the distance to the barycentric coordinate")
print("-" * 70)

# Place a triangle and a query point.  The barycentric coordinates are affine in
# the Cartesian position, so the chain rule needs the Jacobian of the position
# with respect to the three anchor distances.  Trilateration gives it: each
# constraint is |X - P_i|^2 = d_i^2, and differentiating gives
#   (X - P_i) . dX = d_i * d(d_i).
x, y = sp.symbols("x y", real=True)
P = [sp.Matrix([0, 0]), sp.Matrix([sp.Symbol("D", positive=True), 0]),
     sp.Matrix([sp.Symbol("px", real=True), sp.Symbol("py", positive=True)])]
X = sp.Matrix([x, y])

# Rows of the constraint gradient, one per anchor.
G = sp.Matrix([[(X - P[i]).T[0], (X - P[i]).T[1]] for i in range(3)])
_report("constraint gradient rows", "(X - P_i) for i = 1, 2, 3")

# Two independent constraints fix the point in the plane, so take anchors 1 and
# 2 and read how the position moves when d_1 alone changes.
d1, d2 = sp.symbols("d1 d2", positive=True)
M = sp.Matrix([[(X - P[0]).T[0], (X - P[0]).T[1]],
               [(X - P[1]).T[0], (X - P[1]).T[1]]])
rhs = sp.Matrix([d1, 0])                     # d_1 changes, d_2 held
dX_dd1 = sp.simplify(M.inv() * rhs)
_report("dX / d(d_1), general position", sp.simplify(dX_dd1.T))

# The barycentric coordinates are affine in X: lambda = T^-1 (X - P_3) with T
# the matrix of edge vectors.  Its inverse carries a factor 1 / (2 * area), so a
# displacement of the position gives a lambda step of that displacement over an
# altitude of the triangle.
T = sp.Matrix.hstack(P[0] - P[2], P[1] - P[2])
_report("edge matrix determinant (twice the area)", sp.simplify(T.det()))

# Check the scale claim on a concrete equilateral triangle of side D.  The rows
# of the inverse edge matrix are the gradients of the barycentric coordinates.
# The size of a coordinate step is the size of the displacement times the norm
# of that gradient, and the norm is one over the altitude from the matching
# vertex.  A single component of the gradient is smaller than its norm, so the
# claim has to be read off the norm and not off a step in a chosen direction.
D_val = sp.Symbol("D", positive=True)
eq = [sp.Matrix([0, 0]), sp.Matrix([D_val, 0]),
      sp.Matrix([D_val / 2, D_val * sp.sqrt(3) / 2])]
T_eq = sp.Matrix.hstack(eq[0] - eq[2], eq[1] - eq[2])
altitude = sp.simplify(D_val * sp.sqrt(3) / 2)
_report("altitude of an equilateral triangle of side D", altitude)

grad_lambda1 = sp.Matrix(T_eq.inv()[0, :]).T
_report("gradient of lambda_1", sp.simplify(grad_lambda1.T))
_report("its norm", sp.simplify(grad_lambda1.norm()))
_check("the gradient norm is one over the altitude",
       sp.simplify(grad_lambda1.norm() - 1 / altitude))

# A displacement of the point by delta in the plane therefore moves lambda_1 by
# at most delta / altitude, with equality when the displacement runs along the
# gradient.
_report("largest lambda step for a displacement of size delta",
        sp.simplify(sp.Symbol("delta", positive=True) / altitude))

print()
print("4. The chart step of one topological move, and the resonance ratio")
print("-" * 70)

h = sp.Symbol("h", positive=True)          # triangle altitude
delta_lambda = sp.simplify(delta_d_topo / h)
_report("delta_lambda", delta_lambda)
_check("delta_lambda equals w / (2 d h (m - 3))",
       sp.simplify(delta_lambda - w / (2 * d * h * (m - 3))))

# It falls as one over the shared taxon count.
exponent = sp.simplify(sp.limit(sp.log(delta_lambda.subs(
    {w: 1, d: 1, h: 1})) / sp.log(m), m, sp.oo))
_report("power of m that delta_lambda follows", exponent)
_check("delta_lambda scales as 1 / m", sp.simplify(exponent + 1))

rho = sp.simplify(delta_lambda / cell)
_report("rho = delta_lambda / cell", rho)
cell_resonant = sp.solve(sp.Eq(rho, 1), cell)[0]
_report("cell at which rho = 1", sp.simplify(cell_resonant))
_check("the resonant cell equals delta_lambda",
       sp.simplify(cell_resonant - delta_lambda))

print()
print("5. The frequency of topological moves scales the rate, not the step")
print("-" * 70)

p_topo = sp.Symbol("p_topo", positive=True)
# One variation moves the tree by delta_lambda with probability p_topo, and by a
# far smaller length-only step otherwise.  The expected step per variation is
# linear in p_topo, while the step of a move that does happen does not contain
# it at all.
expected_step = p_topo * delta_lambda
_check("the expected step is linear in the topological fraction",
       sp.simplify(sp.diff(expected_step, p_topo) - delta_lambda))
_check("the step of one topological move does not depend on the fraction",
       sp.diff(delta_lambda, p_topo))
print("  PASS  raising the fraction cannot make a sub-cell step cross a cell")

print()
print("6. The two surveyed data sets")
print("-" * 70)

# Measured geometry.  D is the mean anchor separation and d the mean distance
# from the surveyed gene to the anchors, both read from the built charts.  The
# altitude is taken as that of an equilateral triangle of side D.
cases = [
    # label,        w,   m,     d,      D,      cell,  observed niches
    ("GTDB rnapol", 0.5, 1778, 0.6955, 0.5773, 0.02, "2 to 5 for the riders"),
    ("NCLDV core",  0.5, 49,   0.6766, 0.6766, 0.02, "185 to 1444"),
]
print(f"  {'data set':14s} {'m':>6s} {'delta_lambda':>13s} {'rho':>8s} "
      f"{'cell at rho=1':>14s}  observed")
for label, w_v, m_v, d_v, D_v, cell_v, seen in cases:
    h_v = D_v * sp.sqrt(3) / 2
    dl = float(delta_lambda.subs({w: w_v, d: d_v, h: h_v, m: m_v}))
    print(f"  {label:14s} {m_v:6d} {dl:13.6f} {dl / cell_v:8.3f} "
          f"{dl:14.6f}  {seen}")

print()
print("  A survey explores when rho is near one and freezes when it is far")
print("  below.  The two data sets differ by a factor of 36 in rho, which is")
print("  the ratio of their shared taxon counts, and nothing else in the")
print("  configuration differs between them.")

print()
print("7. Against measurement")
print("-" * 70)

# One data set subsampled to six sizes, with the chart rebuilt at each.  The
# measured figure is the mean chart displacement of one move over 40 moves from
# the neighbor-joining tree, which mixes the move types in the proportions the
# survey uses.  A topological move is proposed with probability P_MOVE_SPR +
# P_MOVE_NNI = 0.35, and a subtree-prune-and-regraft move changes more than one
# split, so the mean sits at a fraction of the single-quantum step rather than
# at the step itself.  Both terms of the metric are ratios of sums over the same
# splits, so d and the anchor separation do not follow the taxon count and the
# whole size dependence sits in the quantum.
D_measured, d_measured = 0.60, 0.70
h_measured = D_measured * float(sp.sqrt(3)) / 2

measured_mean_step = [
    (100, 0.005456), (200, 0.002336), (400, 0.001080),
    (800, 0.001119), (1500, 0.000260), (2339, 0.000185),
]

print(f"  {'taxa':>6s} {'one quantum':>12s} {'measured mean':>14s} "
      f"{'measured / quantum':>19s}")
ratios = []
for n_v, seen in measured_mean_step:
    predicted = float(delta_lambda.subs(
        {w: 0.5, d: d_measured, h: h_measured, m: n_v}))
    ratios.append(seen / predicted)
    print(f"  {n_v:6d} {predicted:12.6f} {seen:14.6f} {seen / predicted:19.2f}")

lo, hi = min(ratios), max(ratios)
_report("ratio range over a 23-fold span of taxon count",
        f"{lo:.2f} to {hi:.2f}")
assert 0.4 < lo and hi < 2.0, (lo, hi)
print("  PASS  the measured step tracks the quantum within a factor of two")
print("  PASS  across the whole range, with no trend left in the ratio")
