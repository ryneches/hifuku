"""DRAFT schematic of a hifuku survey, from the synthetic tau = 0.1 run.

Panels: (a) the chart, with each anchor tree drawn unrooted in a bubble that
points at its vertex, and one tree placed by its distances to the anchors;
(b) the niche grid and one move from a parent; (c) three proposals from that
parent, which replace an elite, fill an empty niche, or are discarded; (d)
the elite archive colored by log-likelihood.  A draft figure for the November 2026 lab meeting; not part
of the package.

Run from this directory to write figures/schematic.pdf and its PNG preview:

    python schematic.py figures
"""
import sys
import warnings
from pathlib import Path

import dendropy
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.path import Path as MPath
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, ScaledTranslation

from hifuku.survey_io import Survey
from hifuku.utils import barycentric_to_cartesian

warnings.simplefilter("ignore")

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
# The figures in figures/ are those shown at the talk.  They were drawn at
# commit 07cd182 from the synthetic survey explore-20261120T063308Z, which the
# CUDA engine recorded before it rescaled by powers of two.  That survey was
# replaced in the repository by later runs of the same design, the latest of
# which this script now reads, so a new run draws a figure that differs from
# the talk's in its details.  To draw the talk's figure again:
#
#     git worktree add /tmp/talk-2026-11 07cd182
#     cd /tmp/talk-2026-11
#     mkdir -p datasets/move-mix/explore-20261120T063308Z
#     git show 50021f4:datasets/reference-surveys/explore-20261120T063308Z/geneB__m0-s0.h5 \
#         > datasets/move-mix/explore-20261120T063308Z/geneB__m0-s0.h5
#
# then, in that worktree, set RUN to the file just written (the script of that
# commit names it by an absolute path in the main checkout) and run
# "python schematic.py figures" from docs/talks/2026-11-progress, with
# PYTHONPATH set to the worktree's src.
RUN = (Path(__file__).resolve().parents[3] / "studies" / "move-mix"
       / "results_survey" / "20261211T065635Z" / "geneB__m0-s0.h5")

# Tokens of the reference palette: surface, ink, and one sequential ramp.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d6d5d0"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
        "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("blue", RAMP)
ACCENT = "#2a78d6"

# Layout in points.  Sizes and gaps are fixed in typographic points, so the
# clearance between text and lines does not change with the figure size or
# the axis limits.  Everything attached to a vertex sits on its external
# bisector, the direction pointing away from both edges that meet there;
# every point of the triangle lies more than 90 degrees from it, so nothing
# placed along it can cross the triangle.  A label that names a point moves
# outward in steps of STEP until its box clears the diagram by GAP.
BUBBLE_R = 21.0     # bubble radius
TREE_R = 0.85 * BUBBLE_R   # radius of a drawn anchor tree
TIP_GAP = 4.0       # vertex marker to the tip of the bubble's tail
TAIL = 7.0          # tip of the tail to the bubble's edge
TAIL_HALF = np.radians(18.0)
ARC_GAP = 2.5       # bubble edge to its curved label
LABEL_SIZE = 7.0    # font size of the gene names
NOTE_SIZE = 7.0     # font size of the notes in (b) and (c)
LABEL_GAP = 6.0     # first offset tried for a label
GAP = 3.0           # least clearance between a label and the diagram
STEP = 3.0          # outward step while a label is not clear
MARGIN = 6.0        # content to the edge of the panel

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE})

survey = Survey.load(RUN)
halted = next(r for r in survey.runs if r.surveys[0].halted)
archive = halted.surveys[0].archive
tri = archive.anchors
labels = survey.charts[0].anchors
corners = np.array([tri.P1, tri.P2, tri.P3])


def to_xy(lam1, lam2):
    return barycentric_to_cartesian(lam1, lam2, tri)


def cell_polygon(key):
    """The four corners of a niche, in chart coordinates."""
    i, j = key
    lo = archive.origin
    c = archive.cell
    lam = [(lo + i * c, lo + j * c), (lo + (i + 1) * c, lo + j * c),
           (lo + (i + 1) * c, lo + (j + 1) * c), (lo + i * c, lo + (j + 1) * c)]
    return np.column_stack(to_xy(*np.array(lam).T))


def center(key):
    i, j = key
    return np.array(to_xy(archive.origin + (i + 0.5) * archive.cell,
                          archive.origin + (j + 0.5) * archive.cell))


def unrooted_layout(newick):
    """Edge segments of an unrooted equal-angle drawing, within radius 1.

    Each subtree gets a wedge of angle in proportion to its leaf count, and
    each child sits at its branch length along the middle of its wedge.  The
    drawing is centered on the middle of its bounding box and scaled so that
    its farthest node lies at distance 1 from that center.
    """
    tree = dendropy.Tree.get(data=newick, schema="newick")
    leaves_below = {}
    for node in tree.postorder_node_iter():
        leaves_below[node] = (1 if node.is_leaf() else
                              sum(leaves_below[c] for c in node.child_nodes()))
    pos = {tree.seed_node: np.zeros(2)}
    wedge = {tree.seed_node: (0.0, 2 * np.pi)}
    segments = []
    for node in tree.preorder_node_iter():
        start, end = wedge[node]
        total = sum(leaves_below[c] for c in node.child_nodes())
        for child in node.child_nodes():
            share = (end - start) * leaves_below[child] / total
            wedge[child] = (start, start + share)
            angle = start + share / 2
            length = child.edge.length or 0.0
            pos[child] = pos[node] + length * np.array([np.cos(angle),
                                                        np.sin(angle)])
            segments.append((pos[node], pos[child]))
            start += share
    points = np.array(list(pos.values()))
    mid = 0.5 * (points.min(axis=0) + points.max(axis=0))
    radius = np.hypot(*(points - mid).T).max()
    return [((a - mid) / radius, (b - mid) / radius) for a, b in segments]


fig = plt.figure(figsize=(15, 4.2))
# Four chart panels of one size, and a narrow column for the color bar, so
# the color bar takes no width from a chart panel.
grid = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.045], wspace=0.06)
renderer = fig.canvas.get_renderer()

best = max(archive.elites, key=lambda k: archive.elites[k].logL)


def lams(key):
    l1 = archive.origin + (key[0] + 0.5) * archive.cell
    l2 = archive.origin + (key[1] + 0.5) * archive.cell
    return l1, l2, 1.0 - l1 - l2


# The example tree for (a) and (b): the elite inside the triangle farthest
# from its nearest anchor, so its distances to all three can be seen.
inside = [k for k in archive.elites if min(lams(k)) > 0.0]
example = max(inside, key=lambda k: min(
    np.hypot(*(center(k) - c)) for c in corners))
cells = [cell_polygon(k) for k in archive.elites]
# The grid of (b): the filled niches and their eight neighbors.
near = {(i + a, j + b) for i, j in archive.elites
        for a in (-1, 0, 1) for b in (-1, 0, 1)}
grid_cells = [cell_polygon(k) for k in sorted(near)]


def external_bisector(k):
    """Unit vector pointing away from both edges at vertex ``k``."""
    v = corners[k]
    u = [(corners[m] - v) / np.hypot(*(corners[m] - v))
         for m in range(3) if m != k]
    d = -(u[0] + u[1])
    return d / np.hypot(*d)


def at_vertex(ax, k):
    """A transform from points, measured from vertex ``k``, to the display.

    It goes through the figure's DPI transform, which follows the DPI of
    whatever draws the figure, so the points stay points when the figure is
    saved at another DPI.
    """
    return (Affine2D().scale(1.0 / 72.0) + fig.dpi_scale_trans
            + ScaledTranslation(*corners[k], ax.transData))


def char_width(ch, size):
    """The advance of one character, in points, as the renderer sets it."""
    width, _, _ = renderer.get_text_width_height_descent(
        ch, FontProperties(size=size), ismath=False)
    return width * 72.0 / fig.dpi


def curved_label(ax, t, c, toward, text, size=LABEL_SIZE):
    """Set ``text`` outside a circle of radius BUBBLE_R at ``c``.

    The text is centered opposite the angle ``toward`` and reads left to
    right.  On the upper half of the circle the letters stand on the arc; on
    the lower half they hang from it, upright, with their tops toward the
    circle.
    """
    mid = toward + np.pi
    upper = np.sin(mid) >= 0.0
    cap = 0.72 * size
    r = BUBBLE_R + ARC_GAP + (0.0 if upper else cap)
    widths = [char_width(ch, size) for ch in text]
    s = -0.5 * sum(widths)
    artists = []
    for ch, w in zip(text, widths):
        arc = (s + 0.5 * w) / r
        angle = mid - arc if upper else mid + arc
        p = c + r * np.array([np.cos(angle), np.sin(angle)])
        rotation = np.degrees(angle) + (-90.0 if upper else 90.0)
        artists.append(ax.text(p[0], p[1], ch, transform=t, fontsize=size,
                               color=INK, rotation=rotation,
                               rotation_mode="anchor", ha="center",
                               va="baseline", zorder=4))
        s += w
    return artists


def speech_bubble(ax, k, newick, label):
    """A circle holding an anchor tree, with a tail at vertex ``k`` and the
    gene's name set around the outside opposite the tail."""
    d = external_bisector(k)
    tip = d * TIP_GAP
    c = d * (TIP_GAP + TAIL + BUBBLE_R)
    toward = np.arctan2(*(tip - c)[::-1])
    arc = np.linspace(toward + TAIL_HALF, toward - TAIL_HALF + 2 * np.pi, 90)
    outline = np.vstack([c + BUBBLE_R * np.column_stack([np.cos(arc),
                                                         np.sin(arc)]), tip])
    t = at_vertex(ax, k)
    bubble = Polygon(outline, closed=True, fc=SURFACE, ec=INK_2, lw=0.9,
                     transform=t, zorder=3)
    ax.add_patch(bubble)
    for a, b in unrooted_layout(newick):
        p, q = c + TREE_R * a, c + TREE_R * b
        ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=0.7,
                solid_capstyle="round", transform=t, zorder=4)
    return [bubble] + curved_label(ax, t, c, toward, label)


def text_box(ann):
    """The display box of an annotation's text, without its leader line."""
    return Text.get_window_extent(ann, renderer)


def is_clear(ax, ann, polygons, placed=()):
    """True when the text of ``ann`` clears every polygon, and every box in
    ``placed``, by GAP points."""
    gap = GAP * fig.dpi / 72.0
    box = text_box(ann)
    box = box.from_extents(box.x0 - gap, box.y0 - gap, box.x1 + gap,
                           box.y1 + gap)
    if any(box.overlaps(other) for other in placed):
        return False
    return not any(MPath(ax.transData.transform(p)).intersects_bbox(
        box, filled=True) for p in polygons)


def note(ax, text, at, direction, size=NOTE_SIZE, color=INK):
    """A label for the point ``at``, to be moved out along ``direction``."""
    d = np.asarray(direction, float)
    d = d / np.hypot(*d)
    ha = "left" if d[0] > 0.35 else "right" if d[0] < -0.35 else "center"
    va = "bottom" if d[1] > 0.35 else "top" if d[1] < -0.35 else "center"
    ann = ax.annotate(text, at, xytext=d * LABEL_GAP,
                      textcoords="offset points", ha=ha, va=va,
                      fontsize=size, color=color, zorder=6,
                      bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE,
                                ec="none"),
                      arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.6,
                                      shrinkA=1.0, shrinkB=2.0))
    ann.direction = d
    return ann


def place(ax, notes, polygons):
    """Move each note outward until its text clears ``polygons`` and the
    notes placed before it."""
    placed = []
    for ann in notes:
        distance = LABEL_GAP
        ann.xyann = tuple(ann.direction * distance)
        while (not is_clear(ax, ann, polygons, placed)
               and distance < 300):
            distance += STEP
            ann.xyann = tuple(ann.direction * distance)
        placed.append(text_box(ann))


def extent(ax, artists, data_points):
    """The data box of ``data_points`` and of every artist on the display."""
    to_data = ax.transData.inverted()
    pts = [np.asarray(data_points)]
    for a in artists:
        box = text_box(a) if isinstance(a, Text) else a.get_window_extent(
            renderer)
        pts.append(to_data.transform(box.get_points()))
    pts = np.vstack(pts)
    return pts.min(axis=0), pts.max(axis=0)


def lay_out(panels):
    """One set of limits for every panel, so the frame does not move.

    Every panel has the same size, so one set of limits gives the anchor
    triangle the same scale and position in each.  The limits cover what
    every panel holds, with MARGIN points to spare.  The notes are placed in
    points and the limits are set in data units, so each depends on the
    other; three rounds settle both.
    """
    lo = np.min([p["points"].min(axis=0) for p in panels], axis=0)
    hi = np.max([p["points"].max(axis=0) for p in panels], axis=0)
    for _ in range(3):
        for p in panels:
            p["ax"].set_xlim(lo[0], hi[0])
            p["ax"].set_ylim(lo[1], hi[1])
        fig.canvas.draw()
        for p in panels:
            place(p["ax"], p["notes"], p["obstacles"])
        fig.canvas.draw()
        boxes = [extent(p["ax"], p["fixed"] + p["notes"], p["points"])
                 for p in panels]
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        ax = panels[0]["ax"]
        scale = (ax.transData.transform([1.0, 0.0])
                 - ax.transData.transform([0.0, 0.0]))[0] * 72.0 / fig.dpi
        lo = lo - MARGIN / scale
        hi = hi + MARGIN / scale
    for p in panels:
        p["ax"].set_xlim(lo[0], hi[0])
        p["ax"].set_ylim(lo[1], hi[1])
    fig.canvas.draw()
    for p in panels:
        place(p["ax"], p["notes"], p["obstacles"])


def chart_axes(position, title):
    ax = fig.add_subplot(grid[0, position])
    ax.add_patch(Polygon(corners, closed=True, fill=False, ec=INK_2, lw=0.9,
                         zorder=2))
    for cx, cy in corners:
        ax.plot(cx, cy, "o", color=INK, ms=4, zorder=5)
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    return ax


def vertex_notes(ax):
    return [note(ax, label, corners[k], external_bisector(k), size=8)
            for k, label in enumerate(labels)]


OCCUPIED = "#e4e3df"   # a niche that holds an elite, in (c); not a likelihood
ALPHA = 0.7            # opacity of the archive cells in (d)


def arc_bulge(a, b, rad):
    """The middle of an arc3 arrow from ``a`` to ``b``, and its outward side."""
    d = b - a
    side = np.array([d[1], -d[0]])
    return 0.5 * (a + b) + 0.5 * rad * side, side


def arrow(ax, a, b, rad=0.25, color=INK, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10,
                                 color=color, lw=1.0, zorder=4,
                                 linestyle=(0, (3, 2)) if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}"))


def bearing(k):
    v = center(k) - center(example)
    return np.arctan2(v[1], v[0])


panels = []

# (a) The chart: each anchor tree in a bubble pointing at its vertex, and a
# tree placed by its distances to the three anchors.
ax = chart_axes(0, "(a) The chart and its anchor trees")
fixed = []
for k, label in enumerate(labels):
    fixed += speech_bubble(ax, k, survey.alignment(label).nj_tree.as_newick(),
                           label)
tx, ty = center(example)
for (cx, cy), label in zip(corners, labels):
    ax.plot([tx, cx], [ty, cy], color=INK_2, lw=0.8, ls=(0, (3, 2)))
    fixed.append(ax.annotate(f"$d_{{{label[-1]}}}$",
                             ((tx + cx) / 2, (ty + cy) / 2),
                             textcoords="offset points", xytext=(4, 2),
                             fontsize=8, color=INK_2))
ax.plot(tx, ty, "o", color=ACCENT, ms=6, mec=SURFACE, mew=1.0, zorder=5)
fixed.append(ax.annotate("tree $T$", (tx, ty), textcoords="offset points",
                         xytext=(7, 5), fontsize=8, color=INK))
panels.append(dict(ax=ax, notes=[], obstacles=[], fixed=fixed,
                   points=corners))

# (b) The niche grid and one move from a parent.
ax = chart_axes(1, "(b) Niches and a move")
for p in grid_cells:
    ax.add_patch(Polygon(p, closed=True, fill=False, ec=GRID, lw=0.5))
step = next(k for k in archive.elites
            if k != example
            and abs(k[0] - example[0]) + abs(k[1] - example[1]) == 4)
for key, fill in ((example, RAMP[3]), (step, RAMP[1])):
    ax.add_patch(Polygon(cell_polygon(key), closed=True, fc=fill, ec=INK_2,
                         lw=0.7, zorder=3))
arrow(ax, center(example), center(step), rad=0.3)
bulge, side = arc_bulge(center(example), center(step), 0.3)
notes = vertex_notes(ax) + [
    note(ax, "parent", center(example), (-1.0, 0.25), color=INK_2),
    note(ax, "move", bulge, side, color=INK_2)]
marks = [corners, cell_polygon(example), cell_polygon(step)]
panels.append(dict(ax=ax, notes=notes, obstacles=marks, fixed=[],
                   points=np.vstack([corners] + grid_cells)))

# (c) Placement: three proposals from the same parent.  One lands in an
# occupied niche and beats its elite, one fills an empty niche, and one lands
# in an occupied niche and loses.
ax = chart_axes(2, "(c) Placing a proposal")
for p in grid_cells:
    ax.add_patch(Polygon(p, closed=True, fill=False, ec=GRID, lw=0.5))
for p in cells:
    ax.add_patch(Polygon(p, closed=True, fc=OCCUPIED, ec=GRID, lw=0.5,
                         zorder=2.5))


def hops(k):
    return abs(k[0] - example[0]) + abs(k[1] - example[1])


def turn(a, b):
    """The angle between the bearings of two niches from the parent."""
    return abs(np.angle(np.exp(1j * (bearing(a) - bearing(b)))))


# The three targets lie on the edge of the archive, three to six niches from
# the parent, so each arrow is long enough to read and each note reaches open
# space quickly.  Of those, the three whose bearings from the parent differ
# most are drawn.
filled = set(archive.elites)
on_edge = [k for k in filled if k != example and 3 <= hops(k) <= 6
           and any((k[0] + a, k[1] + b) not in filled
                   for a in (-1, 0, 1) for b in (-1, 0, 1))]
open_niches = [k for k in near - filled if 3 <= hops(k) <= 6]
wins, loses, fills = max(
    ((w, l, f) for w in on_edge for l in on_edge if l != w
     for f in open_niches),
    key=lambda t: (min(turn(t[0], t[1]), turn(t[0], t[2]),
                       turn(t[1], t[2])), -sum(hops(k) for k in t)))
ax.add_patch(Polygon(cell_polygon(example), closed=True, fc=RAMP[3],
                     ec=INK_2, lw=0.7, zorder=3))
ax.add_patch(Polygon(cell_polygon(wins), closed=True, fc=RAMP[3], ec=INK,
                     lw=1.2, zorder=3))
ax.add_patch(Polygon(cell_polygon(fills), closed=True, fc=RAMP[1], ec=INK_2,
                     lw=0.8, ls=(0, (2, 1.5)), zorder=3))
arrow(ax, center(example), center(wins))
arrow(ax, center(example), center(fills))
arrow(ax, center(example), center(loses), color=INK_2, dashed=True)
ax.plot(*center(loses), marker="x", ms=7, mew=1.6, color=INK, zorder=5)


middle = np.mean([center(k) for k in filled], axis=0)


def outward(k):
    """From the middle of the archive through niche ``k``."""
    v = center(k) - middle
    return v / np.hypot(*v)


notes = vertex_notes(ax) + [
    note(ax, "parent", center(example), (-1.0, 0.25), color=INK_2),
    note(ax, "replaces the elite", center(wins), outward(wins), color=INK_2),
    note(ax, "new niche", center(fills), outward(fills), color=INK_2),
    note(ax, "discarded", center(loses), outward(loses), color=INK_2)]
marks = [corners] + cells + [cell_polygon(fills)]
panels.append(dict(ax=ax, notes=notes, obstacles=marks, fixed=[],
                   points=np.vstack([corners] + grid_cells)))

# (d) The archive: one elite per filled niche, colored by log-likelihood.
# The cells are translucent, so the anchor triangle shows through them.
ax = chart_axes(3, "(d) The elite archive")
logl = np.array([archive.elites[k].logL for k in archive.elites])
norm = Normalize(vmin=logl.min(), vmax=logl.max())
cmap_a = LinearSegmentedColormap.from_list(
    "blue_a", [(*to_rgb(c), ALPHA) for c in RAMP])
for key, p in zip(archive.elites, cells):
    ax.add_patch(Polygon(p, closed=True, fc=cmap_a(norm(archive.elites[key]
                                                         .logL)),
                         ec=SURFACE, lw=0.6, zorder=3))
ax.add_patch(Polygon(cell_polygon(best), closed=True, fill=False, ec=INK,
                     lw=1.6, zorder=4))
notes = vertex_notes(ax) + [note(ax, "best tree", center(best), (0.35, -1.0),
                                 size=8)]
panels.append(dict(ax=ax, notes=notes, obstacles=[corners] + cells, fixed=[],
                   points=np.vstack([corners] + cells)))

cax = fig.add_subplot(grid[0, 4])
bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap_a), cax=cax)
bar.set_label("log-likelihood", color=INK)
bar.outline.set_edgecolor(INK_2)

lay_out(panels)

fig.savefig(OUT / "schematic.pdf", bbox_inches="tight")
fig.savefig(OUT / "schematic.png", dpi=110, bbox_inches="tight")
print(f"{len(archive.elites)} niches, best {best}; move {example} -> {step}; "
      f"wins {wins}, fills {fills}, loses {loses}")
