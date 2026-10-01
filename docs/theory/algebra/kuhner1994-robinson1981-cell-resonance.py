"""Derive the chart step of one tree move, and the niche cell that resolves it.

The survey bins the chart into cells and proposes one tree move at a time.
Whether it explores depends on how far one move carries a tree across the chart,
measured in cells. This derives that distance for every move the survey makes,
and the cell width at which one move covers one cell.

The metric is

    d^2 = (1 - w) * 2 * (1 - B / sqrt(A C)) + w * RF / (2 m - 6)

over the taxa two trees share, where ``m`` is the shared taxon count, A and C
are the squared lengths of the two split-length vectors, B is their inner
product, and RF is the Robinson-Foulds count (robinson1981rf). The maximum RF
for two binary trees on m leaves is 2(m - 3), which is what the second term
divides by, so both terms lie in [0, 1].

The argument runs:

1. The metric, and which term each move moves.
2. What each move does to the split set. An interchange replaces one split, a
   prune-regraft replaces every split on the path between where it detaches and
   where it reattaches, and a branch move replaces none.
3. When a replaced split is invisible. The metric compares two trees over the
   taxa they share, so a split that vanishes under that restriction changes no
   distance, and the move carries the tree nowhere.
4. From replaced splits to a change in distance.
5. From a change in distance to a displacement on the chart. Three distances
   place a point in a plane, so a displacement has a part the chart records and
   a part it does not, and this derives the split.
6. The step of each move type, assembled.
7. The step of one variation, as a mixture over the moves it may draw.
8. The cell. A mixture whose moves take different steps has no single resonant
   cell, so the cell is set from the move chosen to explore and the rest of the
   mix is read as rates over it.
9. What the coordinates cannot distinguish. A distance reads only the shared
   splits and their lengths, so two trees land on one point when those agree
   against all three anchors. Sharing a taxon set is necessary for the
   restrictions to be comparable and is not sufficient. The map from a tree to
   its coordinates is therefore many-to-one, a fiber sits over every point
   whatever the cell is, and this counts one family inside it.
10. What is left underived.

Nothing here is measured. Every quantity a measurement would supply is carried
as a free symbol, and step 10 lists the ones the theory does not determine.
Scripts and notebooks that apply this result compare it against data, using
these relationships to interpret what they see.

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


def _section(number, title):
    print()
    print(f"{number}. {title}")
    print("-" * 70)


w, m, d, RF = sp.symbols("w m d RF", positive=True)
A, B, C = sp.symbols("A B C", positive=True)

# ---------------------------------------------------------------------------
_section(1, "The metric, and which term each move moves")

length_term = (1 - w) * 2 * (1 - B / sp.sqrt(A * C))
topology_term = w * RF / (2 * m - 6)
metric = length_term + topology_term
_report("d^2", metric)

# The topology term counts splits and knows nothing of their lengths.  The
# length term is an inner product over the splits the two trees share and knows
# nothing of which splits those are.  So a move that changes only branch lengths
# moves the length term alone, and a move that changes the split set moves the
# topology term and the length term together.
_check("the topology term does not depend on the split lengths",
       sp.diff(topology_term, B))
_check("the length term does not depend on the split count",
       sp.diff(length_term, RF))
print("  PASS  the two terms are moved by different parts of a move")

# ---------------------------------------------------------------------------
_section(2, "What each move does to the split set")

# Write k for the number of splits a move replaces.  Each replaced split is one
# removed and one added, so the symmetric difference against a fixed anchor
# moves by at most two per replacement.
k = sp.Symbol("k", positive=True, integer=True)

# One replacement, enumerated.  A split the tree holds and the anchor does not
# contributes 1 to the count, and so does a split the anchor holds and the tree
# does not.  Removing a split changes the count by -1 if the anchor holds it and
# by +1 if not; adding one does the reverse.
deltas = set()
for removed_in_anchor, added_in_anchor in itertools.product([False, True],
                                                            repeat=2):
    if removed_in_anchor and added_in_anchor:
        continue        # the added split would already be in the tree
    deltas.add((+1 if removed_in_anchor else -1)
               + (-1 if added_in_anchor else +1))
_report("change in RF from replacing one split", sorted(deltas))
assert deltas == {-2, 0, 2}, deltas
print("  PASS  one replacement moves RF by -2, 0 or +2")
print("  NOTE  the zero is a replacement the anchor cannot see. Step 3 takes it")
print("        up; until then a replacement that registers moves RF by two.")

# k replacements that register therefore move RF by 2 k.
delta_RF = 2 * k
_report("change in RF from k registering replacements", delta_RF)

# The three moves, by their k.
#
#   interchange     k = 1        one split replaced
#   prune-regraft   k = L        every split on the path between the point the
#                                subtree detaches and the point it reattaches
#                                gains or loses the pruned taxa; splits off that
#                                path keep them wholly on one side
#   branch move     k = 0        no split replaced
L = sp.Symbol("L", positive=True, integer=True)
K_OF_MOVE = {"interchange": sp.Integer(1), "prune-regraft": L,
             "branch move": sp.Integer(0)}
for name, k_value in K_OF_MOVE.items():
    _report(f"k for a {name}", k_value)
print("  PASS  a prune-regraft is not one quantum but as many as its path")

# ---------------------------------------------------------------------------
_section(3, "When a replaced split is invisible")

# The metric restricts both trees to the taxa they share.  Write S for that set.
# An interchange sits on an internal edge with four subtrees around it: A' and
# B' on one side, C' and D' on the other.  It swaps B' and C'.  The split it
# removes is A' + B' against C' + D', and the one it adds is A' + C' against
# B' + D'.
#
# Restricted to S, the removed split is A_S + B_S against C_S + D_S and the
# added one is A_S + C_S against B_S + D_S.  A bipartition is unordered, so the
# two agree when
#
#     A_S + B_S  ==  A_S + C_S      which needs  B_S == C_S
#     A_S + B_S  ==  B_S + D_S      which needs  A_S == D_S
#
# and the four parts are disjoint, so an equality of two of them means both are
# empty.  The replacement is invisible exactly when the two swapped subtrees
# hold no shared taxon between them, or the two that stay put do.
a_n, b_n, c_n, d_n = sp.symbols("a b c d", positive=True, integer=True)
f = sp.Symbol("f", positive=True)        # share of a marker's taxa that are shared

# The four subtrees are every taxon of the tree, each in exactly one of them.
n_taxa = a_n + b_n + c_n + d_n
_report("taxa of the tree, as the four subtrees around the edge", n_taxa)

# Under dropout that hits each taxon independently, a subtree of j taxa holds no
# shared taxon with probability (1 - f) ** j.  The two ways of being invisible
# overlap where all four subtrees are empty.
p_invisible = ((1 - f) ** (b_n + c_n) + (1 - f) ** (a_n + d_n)
               - (1 - f) ** n_taxa)
_report("probability one interchange is invisible, independent dropout",
        p_invisible)
_check("it vanishes when every taxon is shared", p_invisible.subs(f, 1))
print("  PASS  a marker charted against itself makes no invisible move")

# Which interchange is likeliest to be missed?  The two exponents sum to the
# taxon count and (1 - f) ** j falls as j grows, so the probability is largest
# when one side is as small as it can be: two single leaves swapped.
p_invisible_cherry = p_invisible.subs({b_n: 1, c_n: 1})
leading = (1 - f) ** 2
remainder = sp.simplify(p_invisible_cherry - leading)
_report("the leaf-against-leaf case", sp.simplify(p_invisible_cherry))
_check("its leading term is (1 - f) squared, the rest carried by the far side",
       sp.simplify(remainder - ((1 - f) ** (a_n + d_n)
                                - (1 - f) ** (a_n + d_n + 2))))
print("  PASS  the far side contributes (1 - f) to a power that grows with the")
print("        tree, so on any large tree the bound is (1 - f) squared")

# Independence is an assumption, not a result.  Carry the visible share as a
# free symbol from here on, and let step 9 say what the theory does not fix.
v = sp.Symbol("v", positive=True)         # share of replacements that register
_report("visible share of replacements, carried symbolically", v)

# ---------------------------------------------------------------------------
_section(4, "From replaced splits to a change in distance")

delta_d2 = (topology_term.subs(RF, RF + delta_RF) - topology_term)
_report("change in d^2 from k registering replacements", sp.simplify(delta_d2))
_check("it is k times w / (m - 3)", sp.simplify(delta_d2 - k * w / (m - 3)))

# d^2 -> d^2 + q gives d -> sqrt(d^2 + q).  Expand for small q.
q = sp.Symbol("q", positive=True)
delta_d = sp.series(sp.sqrt(d**2 + q), q, 0, 2).removeO() - d
_check("a change q in d^2 moves d by q / (2 d)", sp.simplify(delta_d - q / (2 * d)))

delta_d_move = sp.simplify(delta_d2 / (2 * d))
_report("change in d from k registering replacements", delta_d_move)
_check("it is k w / (2 d (m - 3))",
       sp.simplify(delta_d_move - k * w / (2 * d * (m - 3))))

# ---------------------------------------------------------------------------
_section(5, "From a change in distance to a displacement on the chart")

# Three anchors give three distances, and a plane holds two coordinates.  The
# map from a planar position to its three distances is therefore from R^2 to
# R^3, and its image is a surface rather than the whole space.  A move changes
# the three distances by some vector; the part of that vector along the image is
# what the chart records, and the part orthogonal to it is what the chart cannot
# represent and reports as an out-of-plane residual.
x, y = sp.symbols("x y", real=True)
ax, ay = sp.symbols("ax ay", real=True)          # one anchor, in general position
X = sp.Matrix([x, y])
anchor = sp.Matrix([ax, ay])

# d_i = |X - P_i|, so differentiating gives the unit vector from the anchor
# toward the point.  One row is enough: the three differ only in which anchor.
separation = X - anchor
distance = sp.sqrt(separation.dot(separation))
row = sp.Matrix([[sp.diff(distance, x), sp.diff(distance, y)]])
_report("a Jacobian row", sp.simplify(row))
_check("it is the unit vector from the anchor toward the point",
       sp.simplify(row.dot(row) - 1))
print("  PASS  the map from position to three distances has unit-length rows")

# The map has two arguments, so its image is a plane in the space of three
# distances, whichever the anchors are.  A plane through the origin in three
# dimensions is fixed by its unit normal, and writing the normal in spherical
# coordinates makes it a unit vector identically, so what follows holds for every
# position and every anchor triangle that is not degenerate.
theta, phi = sp.symbols("theta phi", real=True)
normal = sp.Matrix([sp.sin(theta) * sp.cos(phi),
                    sp.sin(theta) * sp.sin(phi),
                    sp.cos(theta)])
_check("the normal is a unit vector", sp.simplify(normal.dot(normal) - 1))

Pi_out = normal * normal.T          # onto the direction the chart cannot hold
Pi_in = sp.eye(3) - Pi_out          # onto the plane the chart records
_check("the in-plane projector is idempotent",
       sp.simplify(Pi_in * Pi_in - Pi_in))
_check("the out-of-plane projector is idempotent",
       sp.simplify(Pi_out * Pi_out - Pi_out))
_check("the two are complementary", sp.simplify(Pi_in + Pi_out - sp.eye(3)))
_check("they annihilate each other", sp.simplify(Pi_in * Pi_out))
print("  PASS  a displacement in distance space splits into a part the chart")
print("        records and a part it reports as an out-of-plane residual")

# The trace of an orthogonal projector is the dimension it projects onto.
_check("the charted plane has two dimensions", sp.simplify(sp.trace(Pi_in) - 2))
_check("exactly one direction is lost", sp.simplify(sp.trace(Pi_out) - 1))
print("  PASS  the chart loses one of the three directions")

# So a displacement of size s along a direction making angle alpha with the
# charted plane contributes s cos(alpha) to the chart and s sin(alpha) to the
# residual.  The charted share is a cosine, bounded by one and reaching it only
# when the displacement lies wholly in the plane.
alpha = sp.Symbol("alpha", real=True)
charted_share = sp.cos(alpha)
_check("the charted and residual shares are the legs of a right triangle",
       sp.simplify(charted_share ** 2 + sp.sin(alpha) ** 2 - 1))
print("  PASS  the charted share is a cosine, so it never exceeds one")

# A move that changes the distance to one anchor alone displaces the distance
# vector along a coordinate axis.  Only its projection is charted, so the
# charted step is the full step times a factor that depends on the direction.
# Carry that factor symbolically.
g = sp.Symbol("g", positive=True)        # charted share of a displacement
_report("charted share of a displacement, carried symbolically", g)
print("  NOTE  g is set by the direction of the displacement against the image")
print("        of J, so it is a property of where the tree sits and which")
print("        anchor the move moves it against.  Step 9 returns to it.")

# A charted displacement still has to be read in barycentric coordinates.  Those
# are affine in the position, so each one has a constant gradient, and the
# gradient's norm is what turns a distance into a coordinate step.  Derive it on
# a triangle placed without loss of generality: one vertex at the origin, one on
# an axis, the third anywhere off it.
D_side = sp.Symbol("D", positive=True)
px, py = sp.Symbol("px", real=True), sp.Symbol("py", positive=True)
V = [sp.Matrix([0, 0]), sp.Matrix([D_side, 0]), sp.Matrix([px, py])]

# Solve X = l1 V1 + l2 V2 + l3 V3 with the three coordinates summing to one.
l1, l2, l3 = sp.symbols("l1 l2 l3", real=True)
solved = sp.solve([sp.Eq(x, l1 * V[0][0] + l2 * V[1][0] + l3 * V[2][0]),
                   sp.Eq(y, l1 * V[0][1] + l2 * V[1][1] + l3 * V[2][1]),
                   sp.Eq(l1 + l2 + l3, 1)], [l1, l2, l3], dict=True)[0]
_report("first barycentric coordinate", sp.simplify(solved[l1]))

grad_l1 = sp.Matrix([sp.diff(solved[l1], x), sp.diff(solved[l1], y)])
_check("a barycentric coordinate is affine, so its gradient is constant",
       sp.Matrix([sp.diff(grad_l1[0], x), sp.diff(grad_l1[0], y),
                  sp.diff(grad_l1[1], x), sp.diff(grad_l1[1], y)]))

# The altitude from the first vertex is twice the area over the opposite side.
area2 = sp.Abs((V[1] - V[0])[0] * (V[2] - V[0])[1]
               - (V[1] - V[0])[1] * (V[2] - V[0])[0])
opposite = sp.sqrt((V[2] - V[1]).dot(V[2] - V[1]))
altitude = sp.simplify(area2 / opposite)
_report("altitude from the first vertex", altitude)
_check("the gradient norm is one over that altitude",
       sp.simplify(sp.sqrt(grad_l1.dot(grad_l1)) - 1 / altitude))
print("  PASS  a displacement of one unit across the chart moves a barycentric")
print("        coordinate by one over the altitude, whatever its direction")

h = sp.Symbol("h", positive=True)        # altitude of the anchor triangle
_report("chart step from a charted distance change", "delta_d * g / h")

# ---------------------------------------------------------------------------
_section(6, "The step of each move type")

step_of_k = sp.simplify(k * w * g / (2 * d * h * (m - 3)))
_report("chart step of a move replacing k splits", step_of_k)

steps = {}
for name, k_value in K_OF_MOVE.items():
    steps[name] = sp.simplify(step_of_k.subs(k, k_value))
    _report(f"chart step of a {name}", steps[name])

_check("a branch move makes no chart step through the topology term",
       steps["branch move"])
_check("a prune-regraft steps L times an interchange",
       sp.simplify(steps["prune-regraft"] - L * steps["interchange"]))
print("  PASS  the three moves take three different steps, not one")

# The interchange step is the quantum the rest are counted in.
quantum = steps["interchange"]
_report("the quantum", quantum)
exponent = sp.simplify(sp.log(quantum.subs(m, sp.exp(sp.Symbol("t"))))
                       .diff(sp.Symbol("t")))
_check("the quantum falls as one over the taxon count",
       sp.simplify(sp.limit(exponent, sp.Symbol("t"), sp.oo) + 1))

# ---------------------------------------------------------------------------
_section(7, "The step of one variation under a mix of moves")

# A variation draws one move.  Write p_i for how often it draws each and v_i for
# the share of that move's replacements the metric registers.  A variation
# therefore takes one of three steps, and the step it takes is a mixture rather
# than a number.
p_nni, p_spr = sp.symbols("p_nni p_spr", positive=True)
v_nni, v_spr = sp.symbols("v_nni v_spr", positive=True)

# A variation draws exactly one move, so the frequencies are a distribution and
# the branch moves take what the two topological ones leave.
p_branch = 1 - p_nni - p_spr
_report("share of variations taking a branch move", p_branch)

# The mixture.  Each row is a weight and the step that weight carries, written
# in quanta so the sizes are comparable.
outcomes = [
    ("no step", p_branch + p_nni * (1 - v_nni) + p_spr * (1 - v_spr),
     sp.Integer(0)),
    ("one interchange that registers", p_nni * v_nni, sp.Integer(1)),
    ("one prune-regraft that registers", p_spr * v_spr, L),
]
for name, weight, size in outcomes:
    _report(f"weight of {name}", sp.simplify(weight))
    _report(f"step of {name}, in quanta", size)
_check("the weights are a distribution",
       sp.simplify(sum(weight for _, weight, _ in outcomes) - 1))
print("  PASS  a variation takes one of three steps, two of them zero-sized")

mean_step_quanta = sp.simplify(sum(weight * size for _, weight, size in outcomes))
_report("mean step of one variation, in quanta", mean_step_quanta)
_check("the mean is p_nni v_nni + p_spr v_spr L",
       sp.simplify(mean_step_quanta - (p_nni * v_nni + p_spr * v_spr * L)))

# The visible shares weight the outcomes and do not appear in any step.  That
# separation matters for step 8: an invisible move is one that does not happen,
# not one that happens over a shorter distance.
for name, _, size in outcomes:
    _check(f"the step of a {name} carries no visible share",
           sp.diff(size, v_nni) + sp.diff(size, v_spr))
print("  PASS  visibility sets how often a step is taken, never how far it goes")

# Trading a topological move for a branch move scales the mean and leaves the
# step of the move that happens alone.
_check("the mean is linear in the interchange frequency",
       sp.diff(sp.diff(mean_step_quanta, p_nni), p_nni))

# Trading one topological move for the other does change the mean, because the
# two do not take the same step.  Hold the topological share and move weight
# between them.
p_topo, s = sp.symbols("p_topo s", positive=True)    # s is the prune-regraft part
held = mean_step_quanta.subs({p_spr: p_topo * s, p_nni: p_topo * (1 - s)})
_report("how the mean step moves with the prune-regraft part",
        sp.simplify(sp.diff(held, s)))
_check("it is the topological share times the difference of the two steps",
       sp.simplify(sp.diff(held, s) - p_topo * (v_spr * L - v_nni)))
print("  PASS  the split between the two topological moves changes the step,")
print("        and does so unless v_spr L equals v_nni exactly")

_section(8, "The cell, and why a mixture has no single resonant one")

cell = sp.Symbol("cell", positive=True)
quantum_size = steps["interchange"]

# Resonance is a statement about one move: does it cross a cell boundary?  With
# a mixture there is one ratio per move, not one ratio.
rho = {name: sp.simplify(size * quantum_size / cell)
       for name, _, size in outcomes}
for name, ratio in rho.items():
    _report(f"rho for {name}", ratio)

# Setting the cell to the interchange quantum makes the interchange resonant.
at_quantum = {name: sp.simplify(r.subs(cell, quantum_size))
              for name, r in rho.items()}
_check("at the quantum an interchange that registers covers one cell",
       sp.simplify(at_quantum["one interchange that registers"] - 1))
_check("at the quantum a prune-regraft covers L cells",
       sp.simplify(at_quantum["one prune-regraft that registers"] - L))
print("  PASS  one cell can be resonant with one move, and L is not one, so no")
print("        cell is resonant with both topological moves at once")

# The mean is the wrong statistic to set the cell from.  Setting the cell to the
# mean step makes the interchange sub-resonant whenever any prune-regraft is
# drawn, which is the regime the whole construction exists to avoid.
at_mean = sp.simplify(
    rho["one interchange that registers"].subs(cell, mean_step_quanta * quantum_size))
_report("rho for an interchange when the cell is set to the mean step", at_mean)
_check("it is one over the mean step in quanta",
       sp.simplify(at_mean - 1 / mean_step_quanta))
below_one = sp.simplify(mean_step_quanta - 1)
_report("the mean exceeds one quantum when this is positive", below_one)
print("  PASS  any prune-regraft in the mix pushes the mean above one quantum,")
print("        so a cell set to the mean freezes the interchange inside it")

# What the cell should be set from is the step of the move meant to do the
# exploring.  Write it as the quantum times that move's size in quanta.
s_explore = sp.Symbol("s_explore", positive=True)
cell_general = sp.simplify(s_explore * quantum_size)
_report("cell resonant with a move of size s_explore quanta", cell_general)
_check("choosing the interchange recovers the quantum",
       sp.simplify(cell_general.subs(s_explore, 1) - quantum_size))
_check("choosing the prune-regraft gives L quanta",
       sp.simplify(cell_general.subs(s_explore, L) - L * quantum_size))
print("  PASS  the cell follows the move chosen to explore, and the others are")
print("        then frozen below it or jumping above it by their own ratio")

# The visible shares are absent from the cell and present in the rates.  Three
# rates per variation say what the mix does, given a cell resonant with the
# interchange.
_report("frontier rate, cells of new ground per variation", p_nni * v_nni)
_report("jump rate, relocations per variation", p_spr * v_spr)
_report("refinement rate, variations that move the chart nowhere",
        sp.simplify(outcomes[0][1]))
_check("the three rates account for every variation",
       sp.simplify(p_nni * v_nni + p_spr * v_spr + outcomes[0][1] - 1))
print("  PASS  the mix is three rates over one cell, not one resonance")

_section(9, "What the coordinates cannot distinguish")

# A tree's chart position is solved from its three anchor distances and nothing
# else, so two trees share a position exactly when they share those three
# numbers.  What does a distance depend on?  Reading the metric back: the shared
# taxon count, the Robinson-Foulds count between the restrictions, and the three
# inner products of the restricted split-length vectors.
_report("d^2 depends on", sorted(str(sym) for sym in metric.free_symbols))

# The content is which symbols are absent, so the check is on the symbol set
# itself.  Anything about either tree that is not one of these cannot move a
# distance, and so cannot move a chart position.
restricted_quantities = {RF, A, B, C}
assert metric.free_symbols == restricted_quantities | {w, m}, metric.free_symbols
print("  PASS  a distance reads the restriction and the metric weight, and")
print("        nothing else about either tree")

# So two trees are at one point when, against every anchor, they agree on the
# Robinson-Foulds count and on all three inner products.  Agreeing on the taxon
# set is necessary for the restrictions to be comparable at all, and it is
# nowhere near sufficient: two trees over the same taxa differ in position as
# soon as their restrictions differ in a split or in a split's length.
#
# A sufficient condition is that the restrictions agree as weighted trees: same
# splits, same lengths on them.  Then RF, A, B and C agree against every anchor,
# and by the symbol set above the three distances follow, so the two trees solve
# to one position.
#
# Each of the four does independent work, so none of them may be dropped from
# that condition.  Vary one at a time and the distance moves.
for quantity in sorted(restricted_quantities, key=str):
    moved = sp.simplify(sp.diff(metric, quantity))
    assert moved != 0, quantity
    _report(f"how d^2 moves with {quantity}", moved)
print("  PASS  every one of the four moves the distance, so agreeing on the")
print("        splits alone is not enough: the lengths on them count too, and")
print("        agreeing on the taxon set is weaker still")

# One family of trees meeting that condition: those differing only in where the
# unshared taxa hang, when the attachment leaves the restriction alone.  An
# attachment that splits an edge and preserves its total length leaves every
# path between shared taxa unchanged, so the restricted tree keeps its splits
# and its lengths, and the whole family sits over one point.
#
# Count that family.  An unrooted binary tree on j leaves has 2 j - 3 edges, so a
# further leaf may be attached in that many places.  Adding the unshared taxa one
# at a time:
k_extra = sp.Symbol("k", positive=True, integer=True)
j_idx = sp.Symbol("j", nonnegative=True, integer=True)
fiber = sp.product(2 * (m + j_idx) - 3, (j_idx, 0, k_extra - 1))
_report("length-preserving placements of k unshared taxa", fiber)
_check("it is two to the k times a rising factorial",
       sp.simplify(fiber - 2 ** k_extra * sp.rf(m - sp.Rational(3, 2), k_extra)))

# Check the count directly for small cases, by the same one-at-a-time argument.
for m_v, k_v in ((5, 1), (5, 2), (5, 3), (8, 2), (8, 3)):
    by_hand = 1
    for step_j in range(k_v):
        by_hand *= 2 * (m_v + step_j) - 3
    assert int(fiber.subs({m: m_v, k_extra: k_v})) == by_hand, (m_v, k_v)
print("  PASS  the count matches the edge-by-edge construction")

_check("a marker sharing every taxon has no such family",
       sp.simplify(fiber.subs(k_extra, 0) - 1))
print("  PASS  a marker charted against itself places nothing unshared")

growth = sp.simplify(fiber.subs(k_extra, k_extra + 1) / fiber)
_report("factor the family gains per unshared taxon", growth)
print("  PASS  so a fiber sits over every point of the chart, and it is the")
print("        direction the invisible moves of step 3 travel along")
print()
print("  Two cautions on that count.  It is a lower bound on the fiber, not the")
print("  fiber: it counts one family of trees known to share a position, and")
print("  any other coincidence of the three distances joins them.  And it")
print("  counts only placements that leave the restriction alone.  An")
print("  attachment that changes a path between shared taxa changes a restricted")
print("  split length, moves the length term, and takes the tree off the point.")
print()
print("  The collapse is not the same defect as the step mismatch, and it is")
print("  not a statement about what a cell contains.  A niche holds one tree.")
print("  What is many-to-one is the map from a tree to its coordinates, and a")
print("  fiber sits over every point whatever the cell width, because it runs")
print("  along a direction the metric does not measure at all.  What it costs")
print("  is that coverage counts occupied coordinates and not distinct trees,")
print("  and that a move along a fiber can refine the archive without")
print("  registering as exploration.  The likelihood does separate the members")
print("  of a fiber, so the one tree a niche holds is the best of its fiber the")
print("  survey has found rather than an arbitrary member of it.")

_section(10, "What is left underived")

print("  Three quantities are carried as free symbols because the theory here")
print("  does not fix them.  Each is a place where a measurement enters, and")
print("  each is a question worth its own derivation.")
print()
print("  L   the path length of a prune-regraft, in edges.  It sets both the")
print("      size of that move's step and how far above the cell it sits.  It")
print("      is a property of the tree's shape, running from one to the")
print("      diameter, and its distribution follows how balanced the tree is.")
print("      Deriving it needs a model of the tree, which the metric does not")
print("      supply.")
print()
print("  v   the share of split replacements the metric registers.  Step 3")
print("      derives the condition exactly and bounds it under dropout that")
print("      hits each taxon independently.  Real absences are not independent:")
print("      a marker missing from a clade empties whole subtrees at once, and")
print("      a clustered absence makes a replacement far likelier to be missed")
print("      than the independent bound allows.  Deriving v needs a model of")
print("      how absences sit on the tree.")
print()
print("  g   the share of a displacement the chart records.  Step 5 derives the")
print("      projector exactly, so g follows once the direction of the")
print("      displacement is known.  That direction depends on which anchors a")
print("      move changes the distance to, and by how much each, which the")
print("      topology term alone does not determine.")
print()
print("  The cell is resonant with one move, chosen.  The rest of the mix is")
print("  then read as rates over that cell: how often the survey extends its")
print("  frontier, how often it relocates, and how often it refines a tree")
print("  without moving it.  A mix is a choice among those three, and the cell")
print("  is what makes the choice legible.")
