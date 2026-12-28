"""The concept figure of the quartet metric for its theory page.

Three panels follow one quartet through one nearest-neighbor interchange.

(a) An eight-taxon tree and its neighbor across one interchange, which swaps
    b and the cherry (c, d) across the edge above the cherry (a, b).  The
    quartet {a, b, c, e} has type ab|ce in the tree and ac|be in the
    neighbor.  In each tree the edges of the quartet's central path are
    colored, the edges of its pendant paths are dark gray, and the other edges
    are light gray.  Each tree is labeled with the central length c_q and the
    scaled length x of the quartet.
(b) f(x), the probability of the tree's own type, with the quartet of the
    tree of (a) marked; and the Fisher information of the distribution with
    respect to ln x, which is largest at x*.
(c) The distributions over the three types as points sqrt(p) on the positive
    octant of the unit sphere, with the three types at orthogonal unit
    vectors (tavare1986-quartet-resolution.py, section 5).  The octant is
    drawn in an orthographic view from outside it, turned about e_0 and
    raised above the other two axes so that no lines are drawn parallel by
    coincidence, with the origin and the three axes dotted behind the
    surface.  The uniform distribution of the
    star tree is the centroid of the octant, one unit from the origin.  The
    distributions that f gives lie on three great-circle arcs, one from the
    star to each corner.  The path of the interchange runs in
    along the arc of ab|ce as the edge shrinks, and out along the arc of
    ac|be as it grows in the new topology.  The dashed curve is the great
    circle between the two end points, with their Jensen-Shannon divergence.

Every distribution in (c) comes from
``hifuku.metric.quartet.tree_distributions`` on the trees, with the scale
constant that ``QuartetMetric.from_anchors`` gives for the tree of (a) as its
one anchor.  The curves in (b) are the closed forms of f and of the Fisher
information.

The script writes ``quartet-metric-concept.pdf`` and
``quartet-metric-concept.png`` to the folder given:

    python studies/quartet-metric/draw_concept.py --out docs/theory/figures
"""
import argparse
import itertools
from pathlib import Path

import dendropy
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from hifuku.metric import QuartetMetric
from hifuku.metric import quartet as qm
from hifuku.metric import quartet_reference as qr
from hifuku.precision.metric import QUARTET_X_STAR
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--out", required=True, type=Path,
                 help="the folder that the PDF and PNG files go to")
OUT = _ap.parse_args().out

#: The resolution of the PNG file, as for the survey schematic.
PNG_DPI = 300

# Tokens of the reference palette, as in studies/schematic-toy.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d6d5d0"
SPOKE = "#a9a8a2"
ACCENT = "#2a78d6"      # the tree of (a) and its central path
OTHER = "#d6402a"       # the neighbor and its central path

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE})

#: The caption and the alternative text of the figure on the theory page.
CAPTION = (
    "The quartet metric on one quartet through one interchange. (a) An "
    "eight-taxon tree (left) and its neighbor across a nearest-neighbor "
    "interchange (right), which swaps b and the cherry (c, d) across the blue "
    "edge. The quartet {a, b, c, e} has type ab|ce in the tree and ac|be in "
    "the neighbor. Colored edges form its central path, of length c_q, and "
    "dark gray edges its pendant paths. The metric reads c_q as the scaled "
    "length x = k_F c_q / s_T, with s_T the mean length of the tree's "
    "four-taxon subtrees and k_F a constant; s_T changes slightly with the "
    "topology, so x differs between the two trees. (b) Top: f(x), the "
    "probability that the distribution gives the tree's own type. Bottom: the "
    "Fisher information with respect to ln x, the squared speed of the "
    "distribution along its arc in (c) per relative change of c_q. It is "
    "largest at x*, where the calibration places an anchor quartet of mean "
    "central length. (c) Each distribution p over the three types as the "
    "point sqrt(p) on the unit sphere, seen from outside, with the origin and "
    "axes dotted behind the surface. The three certain distributions are "
    "orthogonal unit vectors, so all distributions fill one octant, and the "
    "uniform distribution of the star tree is its centroid. The "
    "distributions that f gives lie on three great-circle arcs from the star "
    "to the corners (ticks of x on the unused arc). In the interchange, the "
    "distribution moves in to the star as the edge shrinks, and out along "
    "the arc of ac|be as the edge grows in the new topology. The divergence "
    "compares the two end points directly (dashed great circle), not along "
    "the path. To first order the divergence is "
    "proportional to the squared angle on this sphere.")
ALT = (
    "Three panels: an eight-taxon tree and its neighbor across one "
    "interchange, with one quartet's central path colored in each; the curve "
    "of f(x) above the Fisher information, which peaks at x*; and one octant "
    "of a sphere seen from outside, with its three axes meeting at the origin "
    "behind it and three arcs on its surface from the star tree at its "
    "centroid to the three quartet types, along which the distribution moves "
    "in from one corner and out toward another during the interchange.")

# ---------------------------------------------------------------------------
# The trees.  The central path of {a, b, c, e} is the one edge E above the
# cherry (a, b).  The interchange across E swaps b and the cherry (c, d).

E_LEN = 0.12
TREE = ("(((a:0.10,b:0.14):{E},(c:0.08,d:0.15):0.06):0.05,"
        "((e:0.11,f:0.20):0.07,(g:0.09,h:0.13):0.04):0.05);")
NEIGHBOR = ("(((a:0.10,(c:0.08,d:0.15):0.06):{E},b:0.14):0.05,"
            "((e:0.11,f:0.20):0.07,(g:0.09,h:0.13):0.04):0.05);")

table = TaxonTable()
anchor = read_tree(TREE.format(E=E_LEN), table, from_string=True)
metric = QuartetMetric.from_anchors([anchor])
K = metric.k
taxa = sorted(int(v) for v in anchor.global_leaf_indices[:anchor.n_leaves])
ALL_QUARTETS = np.array(list(itertools.combinations(taxa, 4)))
NAME = {table.index_of(n): n for n in "abcdefgh"}
QUARTET = np.array([sorted(table.index_of(n) for n in "abce")])
ROW = int(np.flatnonzero((ALL_QUARTETS == QUARTET[0]).all(axis=1))[0])


def distribution(newick, e_len):
    """The distribution of the quartet in the tree and its scaled length, on
    the exhaustive sample, with the framework's k."""
    tree = read_tree(newick.format(E=e_len), table, from_string=True)
    top, central, pendant = qm.quartet_columns(tree, ALL_QUARTETS)
    x = qm.scaled_lengths(central, pendant, K)
    return qm.tree_distributions(top, central, pendant, K)[ROW], x[ROW]


def type_label(t):
    a, b, c, d = (NAME[int(v)] for v in QUARTET[0])
    return [f"{a}{b}|{c}{d}", f"{a}{c}|{b}{d}", f"{a}{d}|{b}{c}"][t]


p_tree, x_tree = distribution(TREE, E_LEN)
p_next, x_next = distribution(NEIGHBOR, E_LEN)
jsd = qr.jsd_bits(p_tree, p_next)
print(f"k = {K:.6g}; x of the quartet in the tree = {x_tree:.6g}, "
      f"in its neighbor = {x_next:.6g}")
print(f"JSD(tree, neighbor) = {jsd:.6g} bits")

# ---------------------------------------------------------------------------
# The sphere.  sqrt(p) puts every distribution on the positive octant of the
# unit sphere, with the certain distribution of type t at the unit vector e_t
# (tavare1986-quartet-resolution.py, section 5).  The uniform distribution, the
# star, goes to u = (1, 1, 1)/sqrt(3), the centroid of the octant on the
# sphere.  The panel is an orthographic view of the octant from outside it,
# with e_0 vertical.  The camera is turned about e_0 by an azimuth and raised
# by an elevation, and neither is symmetric between e_1 and e_2, so that no two
# lines that are not parallel in space are drawn parallel.  The script checks
# this below and reports any pair of drawn directions within PARALLEL_DEG.

U = np.ones(3) / np.sqrt(3.0)
AZIMUTH_DEG = 23.0        # from e_1 toward e_2, about e_0
ELEVATION_DEG = 30.0      # above the plane of e_1 and e_2
PARALLEL_DEG = 9.0        # the view keeps every pair at least 9.8 degrees apart
CLEARANCE = 0.06          # the least drawn distance from the origin to a curve
_az, _el = np.radians(AZIMUTH_DEG), np.radians(ELEVATION_DEG)
VIEW = np.array([np.sin(_el),
                 np.cos(_el) * np.cos(_az),
                 np.cos(_el) * np.sin(_az)])        # toward the camera
UP = np.array([1.0, 0.0, 0.0]) - VIEW[0] * VIEW
UP /= np.linalg.norm(UP)                            # e_0 at the top
RIGHT = np.cross(UP, VIEW)


def project(v):
    """The orthographic screen position of points v (..., 3)."""
    v = np.asarray(v, dtype=float)
    return np.stack([v @ RIGHT, v @ UP], axis=-1)


def to_plane(p):
    """The position of a distribution p over the three types."""
    return project(np.sqrt(np.asarray(p, dtype=float)))


def spoke_point(t, x):
    """The position of type t at scaled length x."""
    fx = 1.0 - (2.0 / 3.0) * np.exp(-x)
    p = np.full(3, (1.0 - fx) / 2.0)
    p[t] = fx
    return to_plane(p)


def great_arc(a, b, n=60):
    """Points of the great circle from unit vector a to unit vector b."""
    omega = np.arccos(np.clip(a @ b, -1.0, 1.0))
    s = np.linspace(0.0, 1.0, n)[:, None]
    return (np.sin((1 - s) * omega) * a + np.sin(s * omega) * b) / np.sin(omega)


CORNERS = project(np.eye(3))


# ---------------------------------------------------------------------------
# The tree drawing for (a): a rooted phylogram.  An edge is central when two of
# the quartet's leaves lie below it, pendant when one or three do.

def draw_tree(ax, newick, e_len, quartet_names, x0, color):
    tree = dendropy.Tree.get(data=newick.format(E=e_len), schema="newick")
    leaves = tree.leaf_nodes()
    for i, leaf in enumerate(leaves):
        leaf.y = -i
    for node in tree.postorder_node_iter():
        if not node.is_leaf():
            node.y = np.mean([c.y for c in node.child_nodes()])
        below = {lf.taxon.label for lf in node.leaf_iter()} & quartet_names
        node.role = {2: "central", 1: "pendant", 3: "pendant"}.get(len(below), "other")
    for node in tree.preorder_node_iter():
        parent = node.parent_node
        node.x = x0 if parent is None else parent.x + node.edge.length
    style = {"central": (color, 2.4), "pendant": (INK_2, 1.6), "other": (GRID, 1.0)}
    for node in tree.preorder_node_iter():
        if node.parent_node is None:
            continue
        c, lw = style[node.role]
        px = node.parent_node.x
        ax.plot([px, node.x], [node.y, node.y], color=c, lw=lw,
                solid_capstyle="round")
        ax.plot([px, px], [node.parent_node.y, node.y], color=c, lw=lw,
                solid_capstyle="round")
    for leaf in leaves:
        name = leaf.taxon.label
        ax.text(leaf.x + 0.012, leaf.y, name, va="center",
                fontweight="bold" if name in quartet_names else "normal",
                color=INK if name in quartet_names else INK_2)


def draw_quartet_tree(ax, origin, size, names, color):
    """A quartet tree as an H: names[0], names[1] on the left, names[2],
    names[3] on the right, with its central path labeled."""
    x0, y0 = origin
    w, h = size
    ax.plot([x0, x0 + w], [y0, y0], color=color, lw=2.4, solid_capstyle="round")
    for (sx, sy), name in zip(((0, 1), (0, -1), (1, 1), (1, -1)), names):
        bx = x0 + sx * w
        tx = bx + (-0.35 if sx == 0 else 0.35) * w
        ax.plot([bx, tx], [y0, y0 + sy * h], color=INK_2, lw=1.6,
                solid_capstyle="round")
        ax.text(tx + (-0.012 if sx == 0 else 0.012), y0 + sy * h, name,
                ha="right" if sx == 0 else "left", va="center", fontweight="bold")
    ax.text(x0 + w / 2, y0 + 0.25 * h, r"$c_q$", ha="center", va="bottom",
            color=color)


# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(7.0, 6.4))
grid = fig.add_gridspec(2, 2, height_ratios=[0.85, 1], hspace=0.22, wspace=0.18,
                        width_ratios=[1, 1.05])
ax_a = fig.add_subplot(grid[0, :])
sub = grid[1, 0].subgridspec(2, 1, hspace=0.15)
ax_f = fig.add_subplot(sub[0])
ax_i = fig.add_subplot(sub[1], sharex=ax_f)
ax_c = fig.add_subplot(grid[1, 1])

# (a) the tree, the interchange, the neighbor.
TREE_X0, NEXT_X0 = 0.0, 1.05
QUARTET_NAMES = set("abce")
draw_tree(ax_a, TREE, E_LEN, QUARTET_NAMES, TREE_X0, ACCENT)
draw_tree(ax_a, NEIGHBOR, E_LEN, QUARTET_NAMES, NEXT_X0, OTHER)
draw_quartet_tree(ax_a, (TREE_X0 + 0.55, -1.6), (0.14, 0.8), "abce", ACCENT)
draw_quartet_tree(ax_a, (NEXT_X0 + 0.55, -1.6), (0.14, 0.8), "acbe", OTHER)
ax_a.text(TREE_X0 + 0.62, -3.1,
          f"type {type_label(0)}\n$c_q$ = {E_LEN:g}, x = {x_tree:.2f}",
          ha="center", va="top", fontsize=7.5, color=INK)
ax_a.text(NEXT_X0 + 0.62, -3.1,
          f"type {type_label(1)}\n$c_q$ = {E_LEN:g}, x = {x_next:.2f}",
          ha="center", va="top", fontsize=7.5, color=INK)
ax_a.add_patch(FancyArrowPatch((0.80, -5.2), (0.98, -5.2), arrowstyle="-|>",
                               mutation_scale=12, color=INK_2, lw=1.2))
ax_a.text(0.89, -5.5, "interchange\nacross the\nblue edge", ha="center",
          va="top", fontsize=7, color=INK_2)
ax_a.text(TREE_X0, 0.9, "tree", fontsize=7.5, color=ACCENT, fontweight="bold")
ax_a.text(NEXT_X0, 0.9, "neighbor", fontsize=7.5, color=OTHER, fontweight="bold")
ax_a.set_xlim(-0.02, 1.9)
ax_a.set_ylim(-7.6, 1.4)
ax_a.axis("off")
ax_a.set_title("(a) one quartet in a tree and in its neighbor", loc="left",
               fontsize=8.5)

# (b) f(x) and the Fisher information with respect to ln x:
#   p = (f, (1-f)/2, (1-f)/2), dp/dx = ((2/3) e^-x, -(1/3) e^-x, -(1/3) e^-x),
#   I(ln x) = x^2 sum (dp/dx)^2 / p.
xd = np.linspace(1e-6, 6.0, 600)
f = 1.0 - (2.0 / 3.0) * np.exp(-xd)
info = xd ** 2 * ((4.0 / 9.0) * np.exp(-2 * xd) / f
                  + 2 * (1.0 / 9.0) * np.exp(-2 * xd) / ((1.0 - f) / 2.0))
x_peak = xd[np.argmax(info)]
print(f"x of the largest Fisher information on the grid = {x_peak:.4f}; "
      f"QUARTET_X_STAR = {QUARTET_X_STAR:.4f}")
ax_f.plot(xd, f, color=INK_2, lw=2.0)
f_tree = 1.0 - (2.0 / 3.0) * np.exp(-x_tree)
ax_f.plot(x_tree, f_tree, "o", ms=6, color=ACCENT, markeredgecolor=SURFACE, mew=1.5)
ax_f.annotate("tree (a)", (x_tree, f_tree), xytext=(6, -12),
              textcoords="offset points", fontsize=7, color=ACCENT)
ax_f.set_ylim(0.3, 1.02)
ax_f.set_yticks([1 / 3, 1.0], ["1/3", "1"])
ax_f.set_ylabel("f(x)")
ax_i.plot(xd, info, color=INK_2, lw=2.0)
ax_i.set_ylabel(r"$I(\ln x)$")
ax_i.set_xlabel(r"scaled length $x = k_F\, c_q / s_T$")
for ax in (ax_f, ax_i):
    ax.axvline(QUARTET_X_STAR, color=GRID, lw=1.0, ls="--")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
ax_i.text(QUARTET_X_STAR, 0.01, f" x* = {QUARTET_X_STAR:.2f}",
          va="bottom", color=INK_2, fontsize=7)
plt.setp(ax_f.get_xticklabels(), visible=False)
ax_f.set_title("(b) from scaled length to distribution", loc="left",
               fontsize=8.5)

# (c) the octant of the sphere, the arcs of the types, and the interchange.
t_tree = int(np.argmax(p_tree))
t_next = int(np.argmax(p_next))
eye = np.eye(3)
origin = project(np.zeros(3))
star = project(U)
# The axes from the origin to the three corners, behind the surface.
for t in range(3):
    ax_c.plot(*np.array([origin, CORNERS[t]]).T, color=SPOKE, lw=0.9, ls=":")
ax_c.plot(*np.array([origin, star]).T, color=SPOKE, lw=0.8, ls=":")
ax_c.plot(*origin, "o", ms=3, color=SPOKE)
# The octant of the sphere: its surface and its three boundary arcs.
outline = np.concatenate([project(great_arc(eye[i], eye[j]))
                          for i, j in ((0, 1), (1, 2), (2, 0))])
ax_c.fill(*outline.T, color=ACCENT, alpha=0.06, lw=0)
ax_c.plot(*outline.T, color=SPOKE, lw=0.9)
# The arcs of the three types, from the star to each corner.
for t in range(3):
    ax_c.plot(*project(great_arc(U, eye[t])).T, color=SPOKE, lw=1.4)
    away = CORNERS[t] - star
    ax_c.text(*(CORNERS[t] + 0.16 * away / np.linalg.norm(away)), type_label(t),
              ha="center", va="center", color=INK_2)
# Ticks of x along the arc that neither tree uses.  Every arc has the same
# scale.
t_free = 3 - t_tree - t_next
for xv, label in ((0.5, "x=0.5"), (1.0, "1"), (2.0, "2"), (4.0, "4")):
    pt = spoke_point(t_free, xv)
    step = spoke_point(t_free, xv * 1.01) - pt
    normal = np.array([-step[1], step[0]]) / np.linalg.norm(step)
    ax_c.plot(*np.array([pt - 0.03 * normal, pt + 0.03 * normal]).T,
              color=INK_2, lw=0.8)
    ax_c.text(*(pt + 0.08 * normal), label, fontsize=6.5, color=INK_2,
              ha="center", va="center")
# The interchange: in along one spoke, out along the other.
lengths = np.linspace(E_LEN, 0.0, 13)
path_in = np.array([to_plane(distribution(TREE, v)[0]) for v in lengths])
path_out = np.array([to_plane(distribution(NEIGHBOR, v)[0]) for v in lengths[::-1]])
ax_c.plot(*path_in.T, color=ACCENT, lw=2.4)
ax_c.plot(*path_out.T, color=OTHER, lw=2.4)
ax_c.annotate("", path_in[7], xytext=path_in[5],
              arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.2))
ax_c.annotate("", path_out[8], xytext=path_out[6],
              arrowprops=dict(arrowstyle="-|>", color=OTHER, lw=1.2))
pt_tree, pt_next = to_plane(p_tree), to_plane(p_next)
chord = project(great_arc(np.sqrt(p_tree), np.sqrt(p_next)))
ax_c.plot(*chord.T, color=INK_2, lw=0.8, ls="--")
ax_c.plot(*pt_tree, "o", ms=7, color=ACCENT, markeredgecolor=SURFACE, mew=1.5)
ax_c.plot(*pt_next, "o", ms=7, color=OTHER, markeredgecolor=SURFACE, mew=1.5)
ax_c.plot(*star, "o", ms=4, color=INK_2)
ax_c.annotate("edge shrinks", path_in[6], xytext=(8, 0),
              textcoords="offset points", fontsize=7, va="center", color=ACCENT)
ax_c.annotate("edge grows in\nthe new topology", path_out[8], xytext=(10, -6),
              textcoords="offset points", fontsize=7, ha="left", va="top",
              color=OTHER)
ax_c.annotate("star\n($c_q$ = 0)", star, xytext=(8, 4),
              textcoords="offset points", fontsize=7, color=INK_2, va="bottom")
mid = chord[len(chord) // 2]
ax_c.annotate(f"JSD = {jsd:.2f} bit", mid, xytext=(-8, 0),
              textcoords="offset points", fontsize=7, ha="right", va="center")
everything = np.vstack([outline, origin[None, :]])
ax_c.set_xlim(everything[:, 0].min() - 0.3, everything[:, 0].max() + 0.3)
ax_c.set_ylim(everything[:, 1].min() - 0.15, everything[:, 1].max() + 0.3)
ax_c.set_aspect("equal")
ax_c.axis("off")
ax_c.set_title("(c) the distributions on the sphere", loc="left", fontsize=8.5)

# Report every pair of straight directions in (c) that the view draws nearly
# parallel.  None of these pairs is parallel in space, so any such pair is a
# coincidence of the view.
_segments = {f"axis e{t}": (np.zeros(3), eye[t]) for t in range(3)}
_segments["origin to star"] = (np.zeros(3), U)
for t in range(3):
    _segments[f"star to e{t}"] = (U, eye[t])
for i, j in ((0, 1), (1, 2), (2, 0)):
    _segments[f"e{i} to e{j}"] = (eye[i], eye[j])
_directions = {}
for name, (a, b) in _segments.items():
    step = project(b) - project(a)
    _directions[name] = step / np.linalg.norm(step)
for (n1, d1), (n2, d2) in itertools.combinations(_directions.items(), 2):
    angle = np.degrees(np.arccos(min(1.0, abs(float(d1 @ d2)))))
    if angle < PARALLEL_DEG:
        print(f"parallel in (c): {n1!r} and {n2!r}, {angle:.1f} degrees apart")
# Report the curves on the surface that the view draws through the origin,
# which lies behind the surface.
for name, curve in (("great circle", chord), ("path in", path_in),
                    ("path out", path_out)):
    gap = float(np.min(np.linalg.norm(curve - origin, axis=1)))
    if gap < CLEARANCE:
        print(f"through the origin in (c): {name!r}, {gap:.3f} from it")

# Report every pair of text labels whose boxes overlap, panel by panel.
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for ax in fig.axes:
    texts = [t for t in ax.texts if t.get_text().strip()]
    boxes = [t.get_window_extent(renderer) for t in texts]
    for (i, bi), (j, bj) in itertools.combinations(enumerate(boxes), 2):
        if bi.overlaps(bj):
            print(f"overlap in {ax.get_title()!r}: "
                  f"{texts[i].get_text()!r} and {texts[j].get_text()!r}")

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "quartet-metric-concept.pdf", bbox_inches="tight")
fig.savefig(OUT / "quartet-metric-concept.png", dpi=PNG_DPI, bbox_inches="tight")
print(f"wrote {OUT / 'quartet-metric-concept.pdf'} and .png")
