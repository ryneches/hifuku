"""Bound the chart domain from the metric, and size the grid that covers it.

The niche grid has two free parameters, the cell width and the extent, and both
have been set by what memory allowed rather than by what the metric admits.
The resolution has a lower bound: a cell finer than the step one topological
move makes is the condition for a survey to explore at all, derived in
kuhner1994-robinson1981-cell-resonance.py.  This script derives the other end.

The metric is

    d^2 = (1 - w) * 2 * (1 - B / sqrt(A C)) + w * RF / (2 m - 6)

over the taxa two trees share.  Both terms are bounded above, so the distance
between any two trees is bounded, and every tree a survey can reach lies within
that distance of each anchor.  The reachable region of the chart is therefore
the intersection of three disks about the anchor triad, and the grid never has
to cover more than that however much memory is available.

The result, in four steps:

1. The length term is at most 2.  A and C are sums of squared branch lengths and
   B is their inner product, and branch lengths are non-negative, so B is
   non-negative and B / sqrt(A C) lies in [0, 1] rather than in [-1, 1].

2. The topology term is at most 1, because the Robinson-Foulds count of two
   binary trees on m leaves is at most 2(m - 3), which is what it divides by.

3. So d <= sqrt(2 - w), with no dependence on the taxon count.  At w = 1/2 that
   is sqrt(3/2), about 1.2247.  Call it R.

4. A barycentric coordinate is affine with gradient of size 1 / h_i, where h_i
   is the altitude from the matching vertex, so a point within R of every anchor
   satisfies

       1 - R / h_i  <=  lambda_i  <=  R / h_i

   which spans 2 R / h_i - 1.  The grid has to cover that and nothing more.

The soft horizon is a separate matter and does not shrink this.  B_frac falling
to its threshold says the metric has stopped resolving two trees, not that they
have stopped being placeable, so a tree past it still lands somewhere inside the
bound.  It qualifies how much to trust a position near the edge rather than
moving the edge.

Ref: kuhner1994 (clade branch score, Eq. 1).
Ref: robinson1981rf (the symmetric-difference count and its maximum 2(m - 3)).
The metric is hifuku.metric.branch_score.CBSMetric; the barycentric gradient of
size 1 / h is checked in kuhner1994-robinson1981-cell-resonance.py.
"""
import sympy as sp


def _check(name, expr):
    simplified = sp.simplify(expr)
    ok = (simplified.is_zero_matrix if isinstance(simplified, sp.MatrixBase)
          else simplified == 0)
    assert ok, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


def _report(name, value):
    print(f"  {name} = {value}")


w, m, RF = sp.symbols("w m RF", positive=True)
A, C, B = sp.symbols("A C B", positive=True)

print("1. Each term of the metric is bounded")
print("-" * 70)

# The length term.  cos = B / sqrt(A C) is a cosine between two vectors of
# non-negative entries, so it lies in [0, 1] and not in [-1, 1].
cos = sp.Symbol("cos", nonnegative=True)
length_term = 2 * (1 - cos)
_report("length term", length_term)
_report("at cos = 1 (identical split lengths)", length_term.subs(cos, 1))
_report("at cos = 0 (no shared length)", length_term.subs(cos, 0))
_check("the length term is at most 2", length_term.subs(cos, 0) - 2)

# The topology term.  RF <= 2(m - 3) for two binary trees on m leaves.
topology_term = RF / (2 * m - 6)
_report("topology term at its maximum RF = 2(m - 3)",
        sp.simplify(topology_term.subs(RF, 2 * (m - 3))))
_check("the topology term is at most 1",
       sp.simplify(topology_term.subs(RF, 2 * (m - 3)) - 1))

print()
print("2. The hard horizon of the metric")
print("-" * 70)

d_sq_max = sp.simplify((1 - w) * 2 + w * 1)
_report("largest d^2", d_sq_max)
_check("largest d^2 is 2 - w", sp.simplify(d_sq_max - (2 - w)))
R_sym = sp.sqrt(2 - w)
_report("largest distance R", R_sym)
_report("R at w = 1/2", sp.nsimplify(R_sym.subs(w, sp.Rational(1, 2))))
_report("R at w = 1/2, numerically", float(R_sym.subs(w, 0.5)))
# It does not depend on the taxon count: both terms are ratios over the same
# splits, which is what makes charts of different overlap comparable.
_check("R does not depend on m", sp.diff(R_sym, m))

print()
print("3. The reachable region of the chart")
print("-" * 70)

R, h = sp.symbols("R h", positive=True)
lam = sp.Symbol("lambda")

# lambda_i is affine with |grad| = 1 / h_i.  Measuring from the matching vertex,
# where lambda_i = 1, and from either opposite vertex, where lambda_i = 0:
lo = sp.simplify(1 - R / h)
hi = sp.simplify(R / h)
_report("lower bound on lambda_i", lo)
_report("upper bound on lambda_i", hi)
span = sp.simplify(hi - lo)
_report("span of lambda_i", span)
_check("the span is 2R/h - 1", sp.simplify(span - (2 * R / h - 1)))

# A grid centered on the origin has to reach the larger of the two in absolute
# value; one placed on the interval only has to cover the span.
centered = sp.simplify(sp.Max(sp.Abs(lo), sp.Abs(hi)))
_report("half-width needed by a grid centered on the origin", centered)

print()
print("4. The grid the two bounds imply")
print("-" * 70)

# cell_resonant = w / (2 d h (m - 3)) from the companion script.
d = sp.Symbol("d", positive=True)
cell_resonant = w / (2 * d * h * (m - 3))
cells_per_side = sp.simplify(span / cell_resonant)
_report("cells per side", cells_per_side)
_check("cells per side is 2 d (m - 3) (2R - h) / w",
       sp.simplify(cells_per_side - 2 * d * (m - 3) * (2 * R - h) / w))

print()
print("  The count grows with the taxon count, because the resolution has to")
print("  follow the quantum while the domain does not move.")

print()
print("5. The two surveyed data sets")
print("-" * 70)

# Measured geometry: D the mean anchor separation, d the mean distance from the
# surveyed gene to the anchors, m the shared taxon count.  The altitude is that
# of an equilateral triangle of side D.
cases = [
    ("GTDB rnapol", 0.5, 1778, 0.6955, 0.5773),
    ("NCLDV core",  0.5, 49,   0.6766, 0.6766),
]

print(f"  {'data set':14s} {'R':>7s} {'h':>7s} {'lambda range':>18s} "
      f"{'span':>7s} {'cell*':>10s} {'cells/side':>11s}")
rows = []
for label, w_v, m_v, d_v, D_v in cases:
    h_v = D_v * float(sp.sqrt(3)) / 2
    R_v = float(R_sym.subs(w, w_v))
    lo_v = float(lo.subs({R: R_v, h: h_v}))
    hi_v = float(hi.subs({R: R_v, h: h_v}))
    span_v = hi_v - lo_v
    cell_v = float(cell_resonant.subs({w: w_v, d: d_v, h: h_v, m: m_v}))
    n_side = span_v / cell_v
    rows.append((label, R_v, h_v, lo_v, hi_v, span_v, cell_v, n_side))
    print(f"  {label:14s} {R_v:7.4f} {h_v:7.4f} "
          f"[{lo_v:7.3f},{hi_v:6.3f}] {span_v:7.3f} {cell_v:10.2e} "
          f"{n_side:11.0f}")

print()
print("6. What that grid costs to index")
print("-" * 70)

# The state of one niche is one flat tree: four float32 per node, plus the
# scalars beside it, which is what makes a dense grid of states unaffordable.
def state_bytes(n_leaves):
    return 4 * (4 * (2 * n_leaves - 1)) + 16


print(f"  {'data set':14s} {'cells':>12s} {'bitmask':>11s} {'int32 index':>13s} "
      f"{'state per niche':>16s}")
for (label, R_v, h_v, lo_v, hi_v, span_v, cell_v, n_side), (_l, _w, m_v, _d,
                                                            _D) in zip(rows,
                                                                       cases):
    cells = n_side ** 2
    leaves = {"GTDB rnapol": 2078, "NCLDV core": 49}[label]
    print(f"  {label:14s} {cells:12.3e} {cells / 8 / 2**20:10.1f}M "
          f"{cells * 4 / 2**30:12.1f}G {state_bytes(leaves) / 1024:15.1f}K")

print()
print("  A bitmask over the whole reachable domain is the only dense form that")
print("  fits.  It costs one bit per cell whatever the occupancy holds, so it")
print("  needs no assumption about the shape of the occupied set.")
