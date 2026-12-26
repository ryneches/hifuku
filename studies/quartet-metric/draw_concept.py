"""The concept figure of the quartet metric for its theory page.

Four panels follow the construction of the metric on one quartet of one
eight-taxon tree.

(a) The quartet {a, b, c, e} in the tree, and the quartet tree that it
    induces.  The edges of the central path are blue, the edges of the
    pendant paths are dark gray, and the other edges are light gray.
(b) The distributions of one quartet over its three types, on the triangle
    whose corners are the three types and whose center is the uniform
    distribution of an unresolved quartet.  As the scaled length x grows, the
    distribution of a tree moves out from the center along the spoke to the
    corner of its type.  The two points are the tree of (a) and its
    neighbor across the central edge, with their Jensen-Shannon divergence.
(c) A nearest-neighbor interchange across the central edge.  The edge
    shrinks to zero, and the distribution moves in to the center.  The edge
    grows again in the new topology, and the distribution moves out along
    another spoke.
(d) f(x), the probability of the type of the tree, and the Fisher
    information of the distribution with respect to ln x, which is largest
    at x*.

Every distribution in (b) and (c) comes from
``hifuku.metric.quartet.tree_distributions`` on the trees, with the scale
constant that ``QuartetMetric.from_anchors`` gives for the tree of (a) as its
one anchor.  The curves in (d) are the closed forms of f and of the Fisher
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
from matplotlib.patches import Polygon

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
ACCENT = "#2a78d6"      # the central path, and the tree of (a)
OTHER = "#d6402a"       # the neighbor across the central edge

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE})

#: The caption and the alternative text of the figure on the theory page.
CAPTION = (
    "The quartet metric on one quartet. (a) The quartet {a, b, c, e} of an "
    "eight-taxon tree and the quartet tree it induces: central path in blue, "
    "pendant paths in dark gray. (b) The distribution of the quartet over its "
    "three types. Each corner is one type and the center is the uniform "
    "distribution of an unresolved quartet. As the scaled length x grows, the "
    "distribution moves from the center toward the corner of the tree's type. "
    "The two points are the tree of (a) and its neighbor across the central "
    "edge. (c) A nearest-neighbor interchange across the central edge: the "
    "distribution moves in to the center as the edge shrinks, and out along "
    "another spoke as it grows in the new topology. (d) f(x), and the Fisher "
    "information with respect to ln x, largest at x*. This triangle is the "
    "space of one quartet's distribution, not the anchor triangle of a chart.")
ALT = (
    "Four panels: an eight-taxon tree with one quartet highlighted and its "
    "quartet tree; a triangle of the three quartet types with the path of a "
    "distribution from the center to one corner; the path of an interchange "
    "through the center of the triangle; and the curves of f(x) and of the "
    "Fisher information, which peaks at x*.")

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
    """The distribution of the quartet in the tree, on the exhaustive sample,
    with the framework's k."""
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
# The triangle.  Corner t is the distribution with all mass on type t.

CORNERS = np.array([[0.0, 1.0], [-np.sqrt(3) / 2, -0.5], [np.sqrt(3) / 2, -0.5]])


def to_plane(p):
    return np.asarray(p) @ CORNERS


def draw_triangle(ax):
    ax.add_patch(Polygon(CORNERS, closed=True, fill=False, edgecolor=GRID, lw=1.0))
    for t in range(3):
        ax.plot(*np.array([[0, 0], CORNERS[t]]).T, color=GRID, lw=0.6, ls=":")
        off = CORNERS[t] * 0.13
        ax.text(*(CORNERS[t] + off), type_label(t), ha="center", va="center",
                color=INK_2)
    ax.plot(0, 0, "o", ms=3, color=INK_2)
    ax.annotate("unresolved", (0, 0), xytext=(6, -10), textcoords="offset points",
                fontsize=7, color=INK_2)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-0.8, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")


def spoke(t, xs):
    f = 1.0 - (2.0 / 3.0) * np.exp(-xs)
    p = np.tile(((1.0 - f) / 2.0)[:, None], (1, 3))
    p[:, t] = f
    return to_plane(p)


# ---------------------------------------------------------------------------
# The tree drawing for (a): a rooted phylogram.  An edge is central when two of
# the quartet's leaves lie below it, pendant when one or three do.

def draw_tree(ax, newick, e_len, quartet_names):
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
        node.x = 0.0 if parent is None else parent.x + node.edge.length
    style = {"central": (ACCENT, 2.4), "pendant": (INK_2, 1.6), "other": (GRID, 1.0)}
    for node in tree.preorder_node_iter():
        if node.parent_node is None:
            continue
        color, lw = style[node.role]
        px = node.parent_node.x
        ax.plot([px, node.x], [node.y, node.y], color=color, lw=lw,
                solid_capstyle="round")
        ax.plot([px, px], [node.parent_node.y, node.y], color=color, lw=lw,
                solid_capstyle="round")
    for leaf in leaves:
        name = leaf.taxon.label
        ax.text(leaf.x + 0.012, leaf.y, name, va="center",
                fontweight="bold" if name in quartet_names else "normal",
                color=INK if name in quartet_names else INK_2)
    ax.axis("off")


def draw_quartet_tree(ax, origin, size):
    """The quartet tree ab|ce as an H, with its central path labeled."""
    x0, y0 = origin
    w, h = size
    ax.plot([x0, x0 + w], [y0, y0], color=ACCENT, lw=2.4, solid_capstyle="round")
    for sx, sy, name in ((0, 1, "a"), (0, -1, "b"), (1, 1, "c"), (1, -1, "e")):
        bx = x0 + sx * w
        tx = bx + (-0.35 if sx == 0 else 0.35) * w
        ax.plot([bx, tx], [y0, y0 + sy * h], color=INK_2, lw=1.6,
                solid_capstyle="round")
        ax.text(tx + (-0.04 if sx == 0 else 0.04), y0 + sy * h, name,
                ha="right" if sx == 0 else "left", va="center", fontweight="bold")
    ax.text(x0 + w / 2, y0 + 0.25 * h, r"$c_q$", ha="center", va="bottom",
            color=ACCENT)


# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(7.0, 5.6))
grid = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.25, wspace=0.15)
ax_a = fig.add_subplot(grid[0, 0])
ax_b = fig.add_subplot(grid[0, 1])
ax_c = fig.add_subplot(grid[1, 0])
sub = grid[1, 1].subgridspec(2, 1, hspace=0.15)
ax_f = fig.add_subplot(sub[0])
ax_i = fig.add_subplot(sub[1], sharex=ax_f)

# (a)
draw_tree(ax_a, TREE, E_LEN, set("abce"))
draw_quartet_tree(ax_a, (0.47, -5.6), (0.16, 0.9))
ax_a.set_xlim(-0.02, 0.85)
ax_a.set_ylim(-7.6, 0.6)
ax_a.set_title("(a) a quartet and its central path", loc="left", fontsize=8.5)

# (b)
draw_triangle(ax_b)
t_tree = int(np.argmax(p_tree))
t_next = int(np.argmax(p_next))
xs = np.linspace(0.0, 6.0, 200)
ax_b.plot(*spoke(t_tree, xs).T, color=ACCENT, lw=2.0)
for xv in (0.5, 1.0, 4.0):
    ax_b.plot(*spoke(t_tree, np.array([xv]))[0], "o", ms=2.5, color=ACCENT)
    ax_b.annotate(f"x = {xv:g}", spoke(t_tree, np.array([xv]))[0], xytext=(-6, 0),
                  textcoords="offset points", fontsize=6.5, color=INK_2,
                  va="center", ha="right")
xs_pt = spoke(t_tree, np.array([QUARTET_X_STAR]))[0]
ax_b.plot(*xs_pt, "D", ms=4, color=SURFACE, markeredgecolor=ACCENT, mew=1.2)
ax_b.annotate("x*", xs_pt, xytext=(-8, -6), textcoords="offset points",
              fontsize=7, color=INK_2, va="center", ha="right")
pt_tree, pt_next = to_plane(p_tree), to_plane(p_next)
ax_b.plot(*np.array([pt_tree, pt_next]).T, color=INK_2, lw=0.8, ls="--")
ax_b.plot(*pt_tree, "o", ms=8, color=ACCENT, markeredgecolor=SURFACE, mew=2)
ax_b.plot(*pt_next, "o", ms=8, color=OTHER, markeredgecolor=SURFACE, mew=2)
mid = (pt_tree + pt_next) / 2
ax_b.annotate(f"JSD = {jsd:.2f} bit", mid, xytext=(-62, -4),
              textcoords="offset points", fontsize=7)
ax_b.annotate("tree (a)", pt_tree, xytext=(8, 4), textcoords="offset points",
              fontsize=7, color=INK)
ax_b.annotate("neighbor", pt_next, xytext=(8, 6), textcoords="offset points",
              fontsize=7, color=INK, ha="left")
ax_b.set_title("(b) the distribution of one quartet", loc="left", fontsize=8.5)

# (c)
draw_triangle(ax_c)
lengths = np.linspace(E_LEN, 0.0, 13)
path_in = np.array([to_plane(distribution(TREE, v)[0]) for v in lengths])
path_out = np.array([to_plane(distribution(NEIGHBOR, v)[0]) for v in lengths[::-1]])
ax_c.plot(*path_in.T, color=ACCENT, lw=2.0)
ax_c.plot(*path_out.T, color=OTHER, lw=2.0)
ax_c.plot(*path_in.T, "o", ms=2.5, color=ACCENT)
ax_c.plot(*path_out.T, "o", ms=2.5, color=OTHER)
ax_c.annotate("", path_in[len(path_in) // 2], xytext=path_in[len(path_in) // 2 - 2],
              arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.2))
ax_c.annotate("", path_out[len(path_out) // 2 + 2], xytext=path_out[len(path_out) // 2],
              arrowprops=dict(arrowstyle="-|>", color=OTHER, lw=1.2))
ax_c.annotate("edge shrinks", path_in[3], xytext=(8, 0), textcoords="offset points",
              fontsize=7, va="center")
ax_c.annotate("edge grows in\nthe new topology", path_out[-4], xytext=(8, 0),
              textcoords="offset points", fontsize=7, va="center")
ax_c.set_title("(c) an interchange across the central edge", loc="left",
               fontsize=8.5)

# (d) f(x) and the Fisher information with respect to ln x:
#   p = (f, (1-f)/2, (1-f)/2), dp/dx = ((2/3) e^-x, -(1/3) e^-x, -(1/3) e^-x),
#   I(ln x) = x^2 sum (dp/dx)^2 / p.
xd = np.linspace(1e-6, 6.0, 600)
f = 1.0 - (2.0 / 3.0) * np.exp(-xd)
info = xd ** 2 * ((4.0 / 9.0) * np.exp(-2 * xd) / f
                  + 2 * (1.0 / 9.0) * np.exp(-2 * xd) / ((1.0 - f) / 2.0))
x_peak = xd[np.argmax(info)]
print(f"x of the largest Fisher information on the grid = {x_peak:.4f}; "
      f"QUARTET_X_STAR = {QUARTET_X_STAR:.4f}")
ax_f.plot(xd, f, color=ACCENT, lw=2.0)
ax_f.set_ylim(0.3, 1.02)
ax_f.set_yticks([1 / 3, 1.0], ["1/3", "1"])
ax_f.set_ylabel("f(x)")
ax_i.plot(xd, info, color=INK_2, lw=2.0)
ax_i.set_ylabel(r"$I(\ln x)$")
ax_i.set_xlabel("scaled length x")
for ax in (ax_f, ax_i):
    ax.axvline(QUARTET_X_STAR, color=GRID, lw=1.0, ls="--")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
ax_i.text(QUARTET_X_STAR, ax_i.get_ylim()[1], " x*", va="top", color=INK_2,
          fontsize=7)
plt.setp(ax_f.get_xticklabels(), visible=False)
ax_f.set_title("(d) the mapping f and where it is most sensitive", loc="left",
               fontsize=8.5)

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
