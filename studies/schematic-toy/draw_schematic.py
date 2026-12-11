"""The schematic of a survey for the theory overview, from one synthetic survey.

Six panels follow the quality-diversity loop that the overview states.

(a) Charts defined by anchor trees: each anchor tree drawn unrooted in a
    bubble that points at its vertex, and one tree placed by its distances to
    the three anchors.
(b) Elite selection and permutation, steps 1 and 2: an elite is selected,
    and one move, a nearest-neighbor interchange, changes a copy of it.
(c) Candidates fill empty niches, steps 3 and 4: a candidate lands in an
    empty niche inside the gate, and is kept.
(d) Low likelihood candidates discarded, steps 3 and 4: a candidate lands in
    a niche whose elite it does not beat, and is discarded.
(e) High likelihood candidates become new elites, steps 3 and 4: a candidate
    beats the elite of its niche, and replaces it.
(f) The elite archive: the archive at the halt, one elite per filled niche,
    shaded by log-likelihood.

Every tree, niche and log-likelihood is real.  The survey is the one that
the survey step of this study writes.  Panels (b) to (e) use the archive at
the end of the survey's first segment, which still holds all three outcomes; a
settled archive holds no candidate that wins.  Each interchange of each elite of that
archive is placed and scored with Hifuku's own code, and one of each outcome is
drawn.  The interchanged branch is red in both trees, and the two subtrees it
exchanges are orange.  A log-likelihood bar around a bubble runs from below
the floor of the gate to the best tree of the archive.  A fine line marks the
floor, the part below it is gray, and the needle marks the tree's
log-likelihood.

The script writes ``survey-schematic.pdf`` and ``survey-schematic.png`` to
the folder given.  The figure step of ``build.py`` runs it:

    python studies/schematic-toy/draw_schematic.py --survey FILE \\
        --early LABEL --out DIR

``--survey`` is the survey file, ``--early`` the label of the segment whose
archive panels (b) to (e) are drawn on.  Panel (f) is drawn from the first
segment that halted.
"""
import argparse
import math
import warnings
from pathlib import Path

import dendropy
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.patheffects import withStroke
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, ScaledTranslation

from hifuku import substitution
from hifuku.alignment import alignment_from_text
from hifuku.framework import alignment_source
from hifuku.moves import nni_move
from hifuku.pruning import log_likelihood
from hifuku.survey_io import Survey

warnings.simplefilter("ignore")

_ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--survey", required=True, type=Path, help="the survey file")
_ap.add_argument("--early", required=True,
                 help="the label of the segment that panels (b) to (e) draw on")
_ap.add_argument("--out", required=True, type=Path,
                 help="the folder that the PDF and PNG files go to")
_args = _ap.parse_args()
OUT = _args.out
RUN = _args.survey
#: The segment whose archive panels (b) to (e) are drawn on.
EARLY = _args.early

#: The resolution of the PNG file, in dots per inch.  The site shows the figure
#: at about the width it has at 150 dpi, so 300 dpi gives a screen of pixel
#: ratio 2 one image pixel for each of its pixels.
PNG_DPI = 300

# Tokens of the reference palette: surface, ink, and one sequential ramp.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d6d5d0"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
        "#0d366b"]
#: The log-likelihood scale of the bars and of the archive in (f): viridis,
#: dark for a low log-likelihood and light for a high one.  The blue ramp above
#: marks niches and the chosen move, which are not on the scale.
LOGL_CMAP = colormaps["viridis"]
ACCENT = "#2a78d6"
MOVED = "#d6402a"       # the interchanged branch
SWAPPED = "#e8923a"     # the two subtrees the interchange exchanges
OCCUPIED = "#e4e3df"    # a niche that holds an elite; not a likelihood
ALPHA = 0.7             # opacity of the archive cells in (f)
GOLD = "#c9962a"        # the ribbon on the tree that holds the niche

#: The rosette ribbon, ``workspace_premium`` in Google's Material Icons, which
#: are under the Apache License 2.0 (``assets/material-icons/LICENSE``).
ICON_FONT = FontProperties(
    fname=Path(__file__).resolve().parent / "assets/material-icons"
    / "MaterialIcons-Regular.ttf")
RIBBON = ""

# Layout in points.  Sizes and gaps are fixed in typographic points, so the
# clearance between text and lines does not change with the figure size or
# the axis limits.  A label that names a point moves outward in steps of STEP
# until its box clears the diagram by GAP.
BUBBLE_R = 24.0     # bubble radius
TREE_R = 0.82 * BUBBLE_R   # radius of a drawn tree
TIP_GAP = 4.0       # target to the tip of the bubble's tail
TAIL = 7.0          # tip of the tail to the bubble's edge
TAIL_HALF = np.radians(18.0)
ARC_GAP = 2.5       # bubble edge, or bar, to a curved label
BAR_GAP = 2.0       # bubble edge to the log-likelihood bar
BAR_W = 4.5         # width of the log-likelihood bar
LABEL_CLEAR = 4.0   # outer edge of a bar to the label above it
#: The part of a log-likelihood bar below the floor of the gate, as a share of
#: the range from the floor to the best tree, and its color.
BAR_BELOW_FLOOR = 0.18
BAR_BELOW = "#bfbdb6"
HALO = [withStroke(linewidth=2.5, foreground=SURFACE)]
LABEL_SIZE = 7.0    # font size of the names on bubbles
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
final = next(r for r in survey.runs if r.surveys[0].halted).surveys[0]
early = survey.run_by_label(EARLY).surveys[0]
archive = final.archive
loop = early.archive
tri = archive.anchors
labels = survey.charts[0].anchors


def on_longest_side(points):
    """The triangle turned about its centroid so that its longest side is
    horizontal and the third vertex is above it, as the chart widget draws it
    (widgets/simplex/simplex.js, onLongestSide).  A rotation moves every point
    of the plane with the vertices, so each niche keeps its place in the
    triangle."""
    points = np.asarray(points, float)
    sides = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    p, q, r = max(sides, key=lambda s: np.hypot(*(points[s[1]] - points[s[0]])))
    mid = points.mean(axis=0)

    def turn(theta):
        rot = np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
        return mid + (points - mid) @ rot.T

    angle = np.arctan2(*(points[q] - points[p])[::-1])
    level = turn(-angle)
    return level if level[r][1] >= level[p][1] else turn(np.pi - angle)


#: The vertices P1, P2 and P3 as the figure draws them.
corners = on_longest_side([tri.P1, tri.P2, tri.P3])


# ---- the three interchanges ------------------------------------------------

# The alignment that the survey file holds, checked against its digest.
alignment = alignment_from_text(
    alignment_source(survey.alignment(early.gene)).decode(), loop.taxon_table)
model = getattr(substitution, survey.framework.model.lower())()
params = early.params
if params.get("logl_margin") is not None:
    MARGIN_NATS = float(params["logl_margin"])
else:
    MARGIN_NATS = float(params["logl_margin_coeff"]) * math.sqrt(
        alignment.n_sites)
host = {k: log_likelihood(loop.tree_at(k), alignment, model)
        for k in loop.elites}
BEST = max(host.values())
FLOOR = BEST - MARGIN_NATS


def hops(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def interchanges():
    """Every interchange of every elite of the loop archive that leaves its
    niche, as ``(parent, niche, tree, logL)``.

    ``nni_move`` draws one interchange at random, so each elite is varied under
    many seeds and each distinct topology is kept once.  An 8-taxon tree has
    ten interchanges, which 120 seeds cover.
    """
    out = []
    for k in sorted(loop.elites):
        parent = loop.tree_at(k)
        seen = {frozenset(parent.split_lengths())}
        for seed in range(120):
            cand, _ = nni_move(parent, loop.taxon_table,
                               np.random.default_rng(seed))
            key = frozenset(cand.split_lengths())
            if key in seen:
                continue
            seen.add(key)
            l1, l2, _ = loop.locate(cand)
            niche = loop.niche_of(l1, l2)
            if niche != k:
                out.append((k, niche, cand,
                            log_likelihood(cand, alignment, model)))
    return out


MOVES = interchanges()
# Kept: an empty niche inside the gate, the nearest to its parent.
FILLS = min((m for m in MOVES if m[1] not in loop.elites and m[3] >= FLOOR),
            key=lambda m: (hops(m[0], m[1]), -m[3]))
# Replaces: one niche away or two, the widest win.
WINS = max((m for m in MOVES if m[1] in loop.elites and m[3] > host[m[1]]
            and hops(m[0], m[1]) <= 2), key=lambda m: m[3] - host[m[1]])
# Discarded: one niche away, inside the gate, losing by a gap that a bar shows.
LOSES = max((m for m in MOVES if m[1] in loop.elites and m[3] >= FLOOR
             and hops(m[0], m[1]) == 1
             and -40.0 <= m[3] - host[m[1]] <= -8.0),
            key=lambda m: host[m[1]] - m[3])


# ---- geometry ----------------------------------------------------------------

def to_xy(lam1, lam2):
    """Barycentric coordinates to the plane of the figure, through the turned
    vertices."""
    lam1, lam2 = np.asarray(lam1, float), np.asarray(lam2, float)
    lam3 = 1.0 - lam1 - lam2
    return (lam1 * corners[0][0] + lam2 * corners[1][0] + lam3 * corners[2][0],
            lam1 * corners[0][1] + lam2 * corners[1][1] + lam3 * corners[2][1])


def cell_polygon(key, arch=loop):
    """The four corners of a niche, in chart coordinates."""
    i, j = key
    lo, c = arch.origin, arch.cell
    lam = [(lo + i * c, lo + j * c), (lo + (i + 1) * c, lo + j * c),
           (lo + (i + 1) * c, lo + (j + 1) * c), (lo + i * c, lo + (j + 1) * c)]
    return np.column_stack(to_xy(*np.array(lam).T))


def center(key, arch=loop):
    i, j = key
    return np.array(to_xy(arch.origin + (i + 0.5) * arch.cell,
                          arch.origin + (j + 0.5) * arch.cell))


def unit(v):
    v = np.asarray(v, float)
    return v / np.hypot(*v)


# ---- drawing trees -----------------------------------------------------------

#: Every tree is rooted beside this taxon before it is drawn, so that two trees
#: one interchange apart are laid out the same way except where they differ.
ROOT_TAXON = sorted(loop.taxon_table.labels)[0]


def _tree(newick):
    tree = dendropy.Tree.get(data=newick, schema="newick",
                             preserve_underscores=True)
    leaf = tree.find_node_with_taxon_label(ROOT_TAXON)
    tree.to_outgroup_position(leaf, update_bipartitions=False)
    below = {}
    for node in tree.postorder_node_iter():
        below[node] = (frozenset([node.taxon.label]) if node.is_leaf() else
                       frozenset().union(*(below[c]
                                           for c in node.child_nodes())))
    return tree, below


def interior_sides(newick):
    """The side away from ROOT_TAXON of every interior branch."""
    tree, below = _tree(newick)
    n = len(below[tree.seed_node])
    return {below[c] for node in tree.preorder_node_iter()
            for c in node.child_nodes() if 2 <= len(below[c]) <= n - 2}


def unrooted_layout(newick, moved=frozenset(), swapped=()):
    """Edge segments of an unrooted equal-angle drawing, within radius 1, each
    with its color.

    Each subtree gets a wedge of angle in proportion to its leaf count, and
    each child sits one unit along the middle of its wedge: the drawing shows
    the topology, and every branch has one length.  The children of a node are
    ordered by their least taxon label, so two trees that differ by one
    interchange are drawn alike.  The branch whose side is ``moved`` is drawn
    in MOVED, and the stem of each subtree in ``swapped``, the branch that
    joins it to the rest of the tree, in SWAPPED.  The drawing is centered on
    the middle of its bounding box and scaled so that its farthest node lies
    at distance 1.
    """
    tree, below = _tree(newick)
    pos = {tree.seed_node: np.zeros(2)}
    wedge = {tree.seed_node: (0.0, 2 * np.pi)}
    segments = []
    for node in tree.preorder_node_iter():
        start, end = wedge[node]
        children = sorted(node.child_nodes(), key=lambda c: min(below[c]))
        total = sum(len(below[c]) for c in children)
        for child in children:
            share = (end - start) * len(below[child]) / total
            wedge[child] = (start, start + share)
            angle = start + share / 2
            pos[child] = pos[node] + np.array([np.cos(angle), np.sin(angle)])
            if below[child] == moved:
                color = MOVED
            elif below[child] in swapped:
                color = SWAPPED
            else:
                color = INK
            segments.append((pos[node], pos[child], color))
            start += share
    points = np.array(list(pos.values()))
    mid = 0.5 * (points.min(axis=0) + points.max(axis=0))
    radius = np.hypot(*(points - mid).T).max()
    return [((a - mid) / radius, (b - mid) / radius, c)
            for a, b, c in segments]


def interchange_marks(parent_newick, cand_newick):
    """``(moved in the parent, moved in the candidate, swapped subtrees)``.

    An interchange removes one interior branch and adds one.  Away from
    ROOT_TAXON, the removed branch holds one shared clade X and one swapped
    clade Y, and the added branch holds X and the other swapped clade Z, so
    the swapped clades are the two differences of the sides.
    """
    p, c = interior_sides(parent_newick), interior_sides(cand_newick)
    (gone,), (new,) = p - c, c - p
    return gone, new, (gone - new, new - gone)


# ---- the figure ----------------------------------------------------------------

fig = plt.figure(figsize=(8.2, 13.2))
# Six chart panels of one width in three rows.  The panel (f) has no color bar:
# the log-likelihood bars of (c) to (e) use the same viridis scale, dark for a
# low log-likelihood and light for a high one.
grid = fig.add_gridspec(3, 2, wspace=0.06, hspace=0.12)
SLOTS = [grid[0, 0], grid[0, 1], grid[1, 0], grid[1, 1], grid[2, 0],
         grid[2, 1]]
renderer = fig.canvas.get_renderer()


def at_point(ax, xy):
    """A transform from points, measured from ``xy`` in data units, to the
    display.  It goes through the figure's DPI transform, so the points stay
    points when the figure is saved at another DPI."""
    return (Affine2D().scale(1.0 / 72.0) + fig.dpi_scale_trans
            + ScaledTranslation(xy[0], xy[1], ax.transData))


def char_width(ch, size):
    """The advance of one character, in points, as the renderer sets it."""
    width, _, _ = renderer.get_text_width_height_descent(
        ch, FontProperties(size=size), ismath=False)
    return width * 72.0 / fig.dpi


def curved_label(ax, t, c, mid, radius, text, size=LABEL_SIZE, color=INK):
    """Set ``text`` outside a circle of ``radius`` at ``c``, centered on the
    angle ``mid``, reading left to right.  On the upper half the letters stand
    on the arc; on the lower half they hang from it, upright.  A halo in the
    surface color breaks the grid lines behind the letters."""
    upper = np.sin(mid) >= 0.0
    r = radius + (0.0 if upper else 0.72 * size)
    widths = [char_width(ch, size) for ch in text]
    s = -0.5 * sum(widths)
    artists = []
    for ch, w in zip(text, widths):
        arc = (s + 0.5 * w) / r
        angle = mid - arc if upper else mid + arc
        p = c + r * np.array([np.cos(angle), np.sin(angle)])
        rotation = np.degrees(angle) + (-90.0 if upper else 90.0)
        artists.append(ax.text(p[0], p[1], ch, transform=t, fontsize=size,
                               color=color, rotation=rotation,
                               rotation_mode="anchor", ha="center",
                               va="baseline", zorder=6, path_effects=HALO))
        s += w
    return artists


def draw_tree(ax, t, c, newick, marks=None):
    """The tree drawn inside a bubble centered at ``c``."""
    moved, swapped = marks if marks else (frozenset(), ())
    for a, b, color in unrooted_layout(newick, moved, swapped):
        p, q = c + TREE_R * a, c + TREE_R * b
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color,
                lw=0.8 if color == INK else 1.8, solid_capstyle="round",
                transform=t, zorder=5)


def bubble(ax, target, direction, newick, label, logl=None, marks=None,
           winner=False, tail=TAIL, label_at=None, bar_center=90.0,
           bar_span=120.0, tip_gap=TIP_GAP):
    """A speech bubble holding a tree, its short tail pointing at ``target``.

    The bubble sits along ``direction`` from the target, just past its tail,
    whose tip stops ``tip_gap`` points short of the target.
    ``logl`` adds a log-likelihood bar, centered at ``bar_center`` degrees and
    ``bar_span`` degrees wide, ``marks`` is ``(moved, swapped)`` for an
    interchange, and ``winner`` adds the ribbon of the tree that holds the
    niche, just before the label.  The label is centered at ``label_at``
    degrees: by default over the bar when there is one, and otherwise
    opposite the tail.  Returns the artists, the bubble's center in points
    from the target, and the transform of those points.
    """
    d = unit(direction)
    tip = d * tip_gap
    c = d * (tip_gap + tail + BUBBLE_R)
    toward = np.arctan2(*(tip - c)[::-1])
    t = at_point(ax, target)
    arc = np.linspace(toward + TAIL_HALF, toward - TAIL_HALF + 2 * np.pi, 90)
    outline = np.vstack([c + BUBBLE_R * np.column_stack(
        [np.cos(arc), np.sin(arc)]), tip])
    shape = Polygon(outline, closed=True, fc=SURFACE, ec=INK_2, lw=0.9,
                    transform=t, zorder=4)
    ax.add_patch(shape)
    artists = [shape]
    if newick is not None:
        draw_tree(ax, t, c, newick, marks)
    if logl is not None:
        artists += logl_bar(ax, t, c, logl, np.radians(bar_center),
                            np.radians(bar_span))
        radius = BUBBLE_R + BAR_GAP + BAR_W + LABEL_CLEAR
        mid = np.radians(label_at if label_at is not None else bar_center)
    else:
        radius = BUBBLE_R + ARC_GAP
        mid = (np.radians(label_at) if label_at is not None
               else toward + np.pi)
    artists += curved_label(ax, t, c, mid, radius, label)
    if winner:
        # The ribbon stands just before the label, on the same circle, so it
        # shares the label's clear space and sits in one place on every bubble.
        width = sum(char_width(ch, LABEL_SIZE) for ch in label)
        upper = np.sin(mid) >= 0.0
        step = (0.5 * width + 8.0) / radius
        at = mid + step if upper else mid - step
        p = c + (radius + 3.0) * np.array([np.cos(at), np.sin(at)])
        artists.append(ax.text(p[0], p[1], RIBBON, fontproperties=ICON_FONT,
                               fontsize=13, color=GOLD, ha="center",
                               va="center", transform=t, zorder=8,
                               path_effects=HALO))
    return artists, c, t


def thought_bubble(ax, t, c, newick, label, marks=None):
    """A cloud holding a tree at ``c``, in the points transform ``t``."""
    theta = np.linspace(0.0, 2 * np.pi, 240)
    r = BUBBLE_R * (1.0 + 0.09 * np.abs(np.sin(5.0 * theta)))
    shape = Polygon(c + np.column_stack([r * np.cos(theta), r * np.sin(theta)]),
                    closed=True, fc=SURFACE, ec=INK_2, lw=0.9, transform=t,
                    zorder=4)
    ax.add_patch(shape)
    draw_tree(ax, t, c, newick, marks)
    return [shape] + curved_label(ax, t, c, np.pi / 2,
                                  1.09 * BUBBLE_R + ARC_GAP, label)


def thought_trail(ax, t, a, b):
    """Three circles rising from ``a`` to ``b``, growing as they go.  Returns
    the artists and the center of the middle circle."""
    artists, middle = [], None
    for share, radius in ((0.22, 2.4), (0.5, 3.6), (0.8, 4.8)):
        p = a + share * (b - a)
        arc = np.linspace(0.0, 2 * np.pi, 40)
        dot = Polygon(p + radius * np.column_stack([np.cos(arc), np.sin(arc)]),
                      closed=True, fc=SURFACE, ec=INK_2, lw=0.9, transform=t,
                      zorder=4)
        ax.add_patch(dot)
        artists.append(dot)
        if share == 0.5:
            middle = p
    return artists, middle


def logl_bar(ax, t, c, logl, center=np.pi / 2, span=np.radians(120.0)):
    """A bar over a bubble, from below the gate's floor on the left to the
    best tree on the right, with a needle at ``logl``.

    The bar spans ``span`` radians centered at ``center``.  It runs clockwise
    over the upper half of the bubble and counterclockwise under the lower
    half, so that a more likely tree reads further to the right either way.
    Its low end, below the floor of the gate, is gray: a tree there cannot
    create a niche.  A fine line marks the floor, and the viridis scale runs
    from the floor to the best tree.  The needle lies within the band of the bar, so
    that it clears the tree inside and the label outside.  The word "logL"
    continues the arc past the high end.
    """
    turn = -1.0 if np.sin(center) >= 0.0 else 1.0
    start, end = center - turn * span / 2, center + turn * span / 2
    r0, r1 = BUBBLE_R + BAR_GAP, BUBBLE_R + BAR_GAP + BAR_W
    low = FLOOR - BAR_BELOW_FLOOR * (BEST - FLOOR)

    def at(value):
        """The angle of a log-likelihood on the bar."""
        share = min(max((value - low) / (BEST - low), 0.0), 1.0)
        return start + share * (end - start)

    n = 56
    edges = np.linspace(start, end, n + 1)
    artists = []
    for i in range(n):
        a = np.linspace(edges[i], edges[i + 1], 4)
        ring = np.vstack([c + r0 * np.column_stack([np.cos(a), np.sin(a)]),
                          c + r1 * np.column_stack([np.cos(a[::-1]),
                                                    np.sin(a[::-1])])])
        value = low + (i + 0.5) / n * (BEST - low)
        fill = (BAR_BELOW if value < FLOOR
                else LOGL_CMAP((value - FLOOR) / (BEST - FLOOR)))
        patch = Polygon(ring, closed=True, fc=fill, ec="none", transform=t,
                        zorder=4)
        ax.add_patch(patch)
        artists.append(patch)
    # The floor of the gate, a fine line across the bar.
    u = np.array([np.cos(at(FLOOR)), np.sin(at(FLOOR))])
    ax.plot(*np.column_stack([c + (r0 + 0.4) * u, c + (r1 - 0.4) * u]),
            color=INK_2, lw=0.7, solid_capstyle="butt", transform=t, zorder=5)
    # The needle, with a light edge so that it reads over the dark end of the
    # scale as well as the light one.
    u = np.array([np.cos(at(logl)), np.sin(at(logl))])
    ax.plot(*np.column_stack([c + r0 * u, c + r1 * u]), color=INK, lw=2.0,
            solid_capstyle="butt", transform=t, zorder=6,
            path_effects=[withStroke(linewidth=3.4, foreground=SURFACE)])
    # "logL" set on the bar's own circle, starting just past its high end.
    size = 6.0
    width = sum(char_width(ch, size) for ch in "logL")
    mid = end + turn * (3.0 + 0.5 * width) / r0
    artists += curved_label(ax, t, c, mid, r0 - 0.5, "logL", size=size,
                            color=INK_2)
    return artists


def rounded_box_with_pointer(x0, y0, width, height, radius, tip, half=5.0):
    """The outline of a rounded box whose side runs out to ``tip``.

    One closed outline, like the bubbles: the pointer is part of the border,
    leaving the side nearer ``tip`` at the height of ``tip``.
    """
    def corner(cx, cy, a0, a1):
        a = np.radians(np.linspace(a0, a1, 10))
        return np.column_stack([cx + radius * np.cos(a),
                                cy + radius * np.sin(a)])

    x1, y1 = x0 + width, y0 + height
    mid = min(max(tip[1], y0 + radius + half), y1 - radius - half)
    lower_left = corner(x0 + radius, y0 + radius, 180, 270)
    lower_right = corner(x1 - radius, y0 + radius, 270, 360)
    upper_right = corner(x1 - radius, y1 - radius, 0, 90)
    upper_left = corner(x0 + radius, y1 - radius, 90, 180)
    if tip[0] > x0 + width / 2:
        pointer = [(x1, mid - half), tip, (x1, mid + half)]
        return np.vstack([lower_left, lower_right, pointer, upper_right,
                          upper_left])
    pointer = [(x0, mid + half), tip, (x0, mid - half)]
    return np.vstack([lower_left, lower_right, upper_right, upper_left,
                      pointer])


def move_menu(ax, t, at, tip, chosen=1):
    """A rounded bubble listing the four moves, with ``chosen`` marked, at
    ``at`` points in the transform ``t``, its pointer reaching ``tip``."""
    names = ["prune-regraft", "interchange", "branch slide", "branch scale"]
    line = 9.0
    width = 64.0
    height = line * len(names) + 6.0
    x0, y0 = at[0] - width / 2, at[1] - height / 2
    outline = rounded_box_with_pointer(x0, y0, width, height, 6.0,
                                       np.asarray(tip, float))
    box = Polygon(outline, closed=True, fc=SURFACE, ec=INK_2, lw=0.9,
                  transform=t, zorder=4)
    ax.add_patch(box)
    artists = [box]
    for i, name in enumerate(names):
        y = y0 + height - 3.0 - line * (i + 0.5)
        if i == chosen:
            ax.add_patch(Rectangle((x0 + 3.0, y - line / 2 + 0.5), width - 6.0,
                                   line - 1.0, fc=RAMP[0], ec=MOVED, lw=0.8,
                                   transform=t, zorder=4.5))
        artists.append(ax.text(x0 + 5.0, y, name, transform=t, fontsize=6.5,
                               color=INK if i == chosen else INK_2,
                               fontweight="bold" if i == chosen else "normal",
                               ha="left", va="center", zorder=6))
    return artists


def external_bisector(k):
    """Unit vector pointing away from both edges at vertex ``k``."""
    v = corners[k]
    u = [unit(corners[m] - v) for m in range(3) if m != k]
    return unit(-(u[0] + u[1]))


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


def place(ax, notes, polygons):
    """Move each note outward until its text clears ``polygons`` and the
    notes placed before it."""
    placed = []
    for ann in notes:
        distance = LABEL_GAP
        ann.xyann = tuple(ann.direction * distance)
        while not is_clear(ax, ann, polygons, placed) and distance < 300:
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
    trim_rows(panels, lo[1], MARGIN / scale)


def trim_rows(panels, floor, margin):
    """Give each row of panels the height that its own panels need.

    The panels keep one set of x limits and one floor, so the triangle has
    the same scale and the same place above the bottom of every panel.  The
    top of each row is the highest content of the row's two panels, and the
    rows of the grid are as tall as their limits, so a row with no tall
    bubble wastes no space above its grid.
    """
    fig.canvas.draw()
    tops = []
    for row in range(0, len(panels), 2):
        tops.append(max(extent(p["ax"], p["fixed"] + p["notes"], p["points"])[1][1]
                        for p in panels[row:row + 2]) + margin)
    for k, p in enumerate(panels):
        p["ax"].set_ylim(floor, tops[k // 2])
        p["ax"].set_anchor("S")
    grid.set_height_ratios([top - floor for top in tops])
    # An axes keeps the box of its grid cell from when it was made, so each
    # takes its cell's box again under the new ratios.
    for k, p in enumerate(panels):
        p["ax"].set_position(SLOTS[k].get_position(fig))


#: The triangle and vertices once the reader has met them in (a): drawn as the
#: frame of the coordinate system, beneath the niches.
FRAME = "#9c9b96"


def chart_axes(position, title, frame_only=False):
    """A chart panel.  In (a) the anchor triangle is the subject; after it,
    ``frame_only`` draws it lighter and beneath the niches, as the frame of
    the coordinate system."""
    ax = fig.add_subplot(SLOTS[position])
    if frame_only:
        ax.add_patch(Polygon(corners, closed=True, fill=False, ec=FRAME,
                             lw=0.7, zorder=1.5))
        for cx, cy in corners:
            ax.plot(cx, cy, "o", color=FRAME, ms=3, zorder=1.6)
    else:
        ax.add_patch(Polygon(corners, closed=True, fill=False, ec=INK_2,
                             lw=0.9, zorder=2))
        for cx, cy in corners:
            ax.plot(cx, cy, "o", color=INK, ms=4, zorder=5)
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    return ax


def move_arrow(ax, a, b, radius, bulge):
    """The move from niche ``a`` to niche ``b``, looping out to one side.

    Two niches one cell apart are too close for a direct arrow to be read, so
    the arrow leaves the center of ``a``, loops out toward ``bulge`` (a
    direction on the page), and comes back with its tip on the center of
    ``b``.  It is drawn in the color of the interchanged branch, which ties it
    to the move and keeps it apart from the gray tails of the bubbles.

    The arrow is an arc of a circle of ``radius`` points through the two
    niche centers.  When the niches are closer than the circle's diameter, the
    arc is the longer of the two, so the arrow loops out and back and stays
    long enough to read.  The circle is fixed on the page, so the arrow is
    recorded here and drawn by ``draw_move_arrows`` once the panels' limits
    are final.
    """
    MOVE_ARROWS.append((ax, np.asarray(a, float), np.asarray(b, float),
                        radius, np.asarray(bulge, float)))


#: Move arrows waiting for the final limits, as
#: ``(axes, from, to, radius, bulge)``.
MOVE_ARROWS = []
#: The length and half width of the head of a move arrow, in points.
HEAD_LENGTH = 4.4
HEAD_HALF_WIDTH = 2.2


def draw_move_arrows():
    """Draw every recorded move arrow, now that the limits are final."""
    for ax, a, b, radius_pt, bulge in MOVE_ARROWS:
        to_display = ax.transData.transform
        to_data = ax.transData.inverted().transform
        A, B = to_display(a), to_display(b)
        chord = float(np.hypot(*(B - A)))
        radius = max(radius_pt * fig.dpi / 72.0, 0.55 * chord)
        along = (B - A) / chord
        out = np.array([along[1], -along[0]])
        if out @ bulge < 0.0:
            out = -out
        # The center lies on the side the arc bulges to, which makes the arc
        # through A and B on that side the longer one.
        center_point = 0.5 * (A + B) + math.sqrt(
            radius ** 2 - (0.5 * chord) ** 2) * out
        t0 = math.atan2(*(A - center_point)[::-1])
        t1 = math.atan2(*(B - center_point)[::-1])
        far = math.atan2(out[1], out[0])
        # Of the two ways round from A to B, take the one that passes the
        # point of the circle farthest out from the chord.
        ccw = (t1 - t0) % (2 * math.pi)
        passes = (far - t0) % (2 * math.pi) < ccw
        sweep = ccw if passes else ccw - 2 * math.pi
        # The head is a triangle whose base sits on the arc HEAD_LENGTH short
        # of the target and whose tip is the target, so it points along the
        # chord of its own length of arc and meets the shaft without a kink.
        px = fig.dpi / 72.0
        length = HEAD_LENGTH * px
        back = math.copysign(2.0 * math.asin(min(1.0, length / (2 * radius))),
                             sweep)
        theta = t0 + np.linspace(0.0, sweep - back, 64)
        shaft = center_point + radius * np.column_stack([np.cos(theta),
                                                         np.sin(theta)])
        base = shaft[-1]
        axis = (B - base) / np.hypot(*(B - base))
        side = np.array([-axis[1], axis[0]]) * HEAD_HALF_WIDTH * px
        head = np.vstack([B, base + side, base - side])
        # The loop passes under the bubbles; its head is drawn over them, so
        # that a tail pointing at the same niche cannot hide it.
        ax.plot(*to_data(shaft).T, color=MOVED, lw=1.3, solid_capstyle="butt",
                zorder=3.7)
        ax.add_patch(Polygon(to_data(head), closed=True, fc=MOVED, ec=MOVED,
                             lw=0.6, zorder=4.6))


# The filled niches of the loop archive, drawn in panels (b) to (e).
loop_cells = [cell_polygon(k) for k in loop.elites]


def _reach(arch):
    """How far below zero each barycentric coordinate of a filled niche goes,
    as ``(lambda_1, lambda_2, lambda_3)``."""
    worst = np.zeros(3)
    for i, j in arch.elites:
        for a in (0, 1):
            for b in (0, 1):
                l1 = arch.origin + (i + a) * arch.cell
                l2 = arch.origin + (j + b) * arch.cell
                worst = np.maximum(worst, [-l1, -l2, -(1.0 - l1 - l2)])
    return worst


#: How far the graticule extends the triangle in each barycentric coordinate:
#: enough to hold every filled niche of both archives, and no further, so the
#: grid covers the triangle and only the sides where niches lie outside it.
REACH = np.maximum(_reach(loop), _reach(archive)) + 0.02

#: How far each grid line runs past the region the graticule covers, as a
#: fraction of a cell.
GRID_OVERHANG = 0.2

#: The corners of the region the graticule covers, where every lambda_k is at
#: least -REACH[k]: the extent that panels (b) to (f) must show.
GRID_EXTENT = np.column_stack(to_xy(
    np.array([-REACH[0], 1.0 + REACH[1] + REACH[2], -REACH[0]]),
    np.array([-REACH[1], -REACH[1], 1.0 + REACH[0] + REACH[2]])))


def graticule(ax, arch=loop):
    """The niche grid as lines of constant barycentric coordinate.

    The lines cover the anchor triangle, extended by REACH on each side, so
    that the grid reads as the triangle's own coordinate system rather than as
    a pattern behind it.
    """
    m1, m2, m3 = REACH
    # Each line runs GRID_OVERHANG of a cell past the region at both ends, so
    # that the short lines near the corners read as lines of the grid.
    over = GRID_OVERHANG * arch.cell
    for i in np.arange(-60, 61):
        lam = arch.origin + i * arch.cell
        # lambda_1 = lam, with lambda_2 >= -m2 and lambda_3 >= -m3.
        if -m1 <= lam <= 1.0 + m2 + m3:
            x, y = to_xy(np.array([lam, lam]),
                         np.array([-m2 - over, 1.0 + m3 - lam + over]))
            ax.plot(x, y, color=GRID, lw=0.5, zorder=1)
        # lambda_2 = lam, with lambda_1 >= -m1 and lambda_3 >= -m3.
        if -m2 <= lam <= 1.0 + m1 + m3:
            x, y = to_xy(np.array([-m1 - over, 1.0 + m3 - lam + over]),
                         np.array([lam, lam]))
            ax.plot(x, y, color=GRID, lw=0.5, zorder=1)


def loop_panel(position, title):
    """A chart panel with the grid and the filled niches of the loop archive."""
    ax = chart_axes(position, title, frame_only=True)
    graticule(ax)
    for p in loop_cells:
        ax.add_patch(Polygon(p, closed=True, fc=OCCUPIED, ec=GRID, lw=0.5,
                             zorder=2.5))
    return ax


def nwk(tree):
    return tree.as_newick()


panels = []

# (a) The chart: each anchor tree in a bubble pointing at its vertex, and a
# tree placed by its distances to the three anchors.
ax = chart_axes(0, "(a) Charts defined by anchor trees")
fixed = []
# The triangle lies on its longest side, so the bubbles of the two ends of the
# base sit out along the base, and the bubble of the apex sits above it.
_apex = int(np.argmax(corners[:, 1]))
ANCHOR_DIRECTIONS = [(0.0, 1.0) if k == _apex
                     else (float(np.sign(corners[k][0] - corners[_apex][0])), 0.0)
                     for k in range(3)]
for k, label in enumerate(labels):
    artists, _, _ = bubble(ax, corners[k], ANCHOR_DIRECTIONS[k],
                           survey.alignment(label).nj_tree.as_newick(), label,
                           label_at=90.0)
    fixed += artists
inside = [k for k in archive.elites
          if min(*(archive.origin + (np.array(k) + 0.5) * archive.cell),
                 1 - sum(archive.origin + (np.array(k) + 0.5) * archive.cell))
          > 0.0]
example = max(inside, key=lambda k: min(
    np.hypot(*(center(k, archive) - c)) for c in corners))
tx, ty = center(example, archive)
for k, (cx, cy) in enumerate(corners, 1):
    ax.plot([tx, cx], [ty, cy], color=INK_2, lw=0.8, ls=(0, (3, 2)))
    fixed.append(ax.annotate(f"$s_{{{k}}}$", ((tx + cx) / 2, (ty + cy) / 2),
                             textcoords="offset points", xytext=(4, 2),
                             fontsize=8, color=INK_2))
ax.plot(tx, ty, "o", color=ACCENT, ms=6, mec=SURFACE, mew=1.0, zorder=5)
# The triangle lies on its longest side, so the tree is close to the base, and
# its label goes below it, outside the triangle, clear of the s labels.
fixed.append(ax.annotate("tree $T$", (tx, ty), textcoords="offset points",
                         xytext=(0, -7), ha="center", va="top", fontsize=8,
                         color=INK))
panels.append(dict(ax=ax, notes=[], obstacles=[], fixed=fixed,
                   points=corners))


def parent_and_candidate(move):
    parent, niche, cand, logl = move
    gone, new, swapped = interchange_marks(nwk(loop.tree_at(parent)),
                                           nwk(cand))
    return (gone, swapped), (new, swapped)


#: How far short of the parent's niche center the tail of its bubble in (b)
#: stops, in points: the tail ends at the niche's border, not inside it.
PARENT_TIP_GAP = 8.0


# (b) Steps 1 and 2: the elite of one niche is selected, and an interchange
# changes a copy of it.  The candidate is not placed yet, so it rises above the
# parent's bubble as a thought, and the menu of moves points at the trail
# between them.
parent, _niche, cand, _logl = FILLS
pmarks, cmarks = parent_and_candidate(FILLS)
ax = loop_panel(1, "(b) Elite selection and permutation")
ax.add_patch(Polygon(cell_polygon(parent), closed=True, fc=RAMP[3], ec=INK_2,
                     lw=0.8, zorder=3))
# The parent's bubble points sideways at its niche, from the left, where the
# grid is narrow, so that most of the grid, which the reader meets in this
# panel, stays in view.  The thought rises straight up from the bubble, and
# the menu sits to the right of the trail.
fixed, pc, t = bubble(ax, center(parent), (-1.0, 0.0),
                      nwk(loop.tree_at(parent)), "parent", marks=pmarks,
                      tip_gap=PARENT_TIP_GAP)
cloud = pc + np.array([0.0, 2.0 * BUBBLE_R + 34.0])
fixed += thought_bubble(ax, t, cloud, nwk(cand), "candidate", marks=cmarks)
trail, middle = thought_trail(ax, t, pc + np.array([0.0, BUBBLE_R + 2.0]),
                              cloud - np.array([0.0, 1.09 * BUBBLE_R + 2.0]))
fixed += trail
fixed += move_menu(ax, t, middle + np.array([48.0, 0.0]),
                   middle + np.array([6.0, 0.0]))
panels.append(dict(ax=ax, notes=[], obstacles=[], fixed=fixed,
                   points=np.vstack([corners, GRID_EXTENT])))


#: The placement of the two bubbles and the move arrow of each outcome panel,
#: tuned by eye so that the text clears the grid, the triangle and the other
#: bubble, and the arrow clears the tails.  For each bubble: the direction of
#: the bubble from its niche, the center and the span of its bar, and the
#: center of its label, all in degrees.  A label of None follows the bar, or
#: for a bubble without one, sits opposite its tail.  For the arrow: the
#: radius of its circle in points, and the direction on the page it loops out
#: to.
LOOKS = {
    # The parent's niche is up and to the left of the empty niche, so the
    # candidate stands above it and the empty bubble drops to the right.
    "kept": {"candidate": (105.0, 90.0, 100.0, None),
             "other": (-10.0, 60.0, 100.0, 60.0),
             "arrow": (9.0, (0.0, -1.0))},
    # The two bubbles lean together, so that their tails point down at the
    # niche.
    "discarded": {"candidate": (130.0, 100.0, 100.0, None),
                  "other": (50.0, 80.0, 90.0, None),
                  "arrow": (8.5, (0.0, -1.0))},
    "replaces": {"candidate": (130.0, 100.0, 100.0, None),
                 "other": (50.0, 80.0, 90.0, None),
                 "arrow": (7.7, (0.0, -1.0))},
}
#: How far short of the niche center the tails of the outcome panels stop, in
#: points: far enough that the tails cross the niche's border without reaching
#: in to the move arrow.
OUTCOME_TIP_GAP = 13.0


def outcome_panel(position, title, move, verdict):
    """Steps 3 and 4: the candidate is placed in the niche it lands in.

    The candidate's bubble points at the niche from the left, and the elite's
    bubble, or an empty one for an empty niche, from the right.  The ribbon
    marks the tree that holds the niche after the step.
    """
    parent, niche, cand, logl = move
    _pmarks, cmarks = parent_and_candidate(move)
    ax = loop_panel(position, title)
    ax.add_patch(Polygon(cell_polygon(parent), closed=True, fc=RAMP[3],
                         ec=INK_2, lw=0.8, zorder=3))
    contested = niche in loop.elites
    ax.add_patch(Polygon(cell_polygon(niche), closed=True,
                         fc=RAMP[1] if contested else SURFACE, ec=INK_2,
                         lw=0.8, ls="-" if contested else (0, (2, 1.5)),
                         zorder=3))
    look = LOOKS[verdict]
    move_arrow(ax, center(parent), center(niche), *look["arrow"])
    fixed = []

    def place_at(key):
        """``bubble`` keywords for one bubble of this panel."""
        angle, bar_center, bar_span, label_at = look[key]
        a = np.radians(angle)
        return dict(direction=(np.cos(a), np.sin(a)), bar_center=bar_center,
                    bar_span=bar_span, label_at=label_at,
                    tip_gap=OUTCOME_TIP_GAP)

    artists, _, _ = bubble(ax, center(niche), newick=nwk(cand),
                           label="candidate", logl=logl, marks=cmarks,
                           winner=verdict in ("kept", "replaces"),
                           **place_at("candidate"))
    fixed += artists
    if contested:
        artists, _, _ = bubble(ax, center(niche),
                               newick=nwk(loop.tree_at(niche)), label="elite",
                               logl=host[niche],
                               winner=verdict == "discarded",
                               **place_at("other"))
    else:
        artists, _, _ = bubble(ax, center(niche), newick=None, label="empty",
                               **place_at("other"))
    fixed += artists
    panels.append(dict(ax=ax, notes=[], obstacles=[], fixed=fixed,
                       points=np.vstack([corners, GRID_EXTENT])))


outcome_panel(2, "(c) Candidates fill empty niches", FILLS, "kept")
outcome_panel(3, "(d) Low likelihood candidates discarded", LOSES,
              "discarded")
outcome_panel(4, "(e) High likelihood candidates become new elites", WINS,
              "replaces")

# (f) The result: the archive at the halt, one elite per filled niche, colored
# by log-likelihood.  The cells are translucent, so the anchor triangle shows
# through them.
ax = chart_axes(5, "(f) The elite archive", frame_only=True)
graticule(ax, archive)
final_cells = [cell_polygon(k, archive) for k in archive.elites]
logl = np.array([archive.elites[k].logL for k in archive.elites])
norm = Normalize(vmin=logl.min(), vmax=logl.max())
_steps = LOGL_CMAP(np.linspace(0.0, 1.0, 256))
_steps[:, 3] = ALPHA
cmap_a = ListedColormap(_steps)
for key, p in zip(archive.elites, final_cells):
    ax.add_patch(Polygon(p, closed=True,
                         fc=cmap_a(norm(archive.elites[key].logL)),
                         ec=SURFACE, lw=0.6, zorder=3))
best = max(archive.elites, key=lambda k: archive.elites[k].logL)
# The best tree: a ring on its niche, and a label in the upper left of the
# grid, joined by a gentle arc that crosses as little of the grid as it can.
ax.plot(*center(best, archive), "o", mfc="none", mec=INK, mew=1.4, ms=8,
        zorder=4)
corner_points = np.vstack(final_cells)
label_at = (corner_points[:, 0].min(),
            corner_points[:, 1].max() + 0.04 * np.ptp(corners[:, 1]))
best_label = ax.annotate(
    "best tree", center(best, archive), xytext=label_at, textcoords="data",
    ha="center", va="bottom", fontsize=8, color=INK, zorder=7,
    bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"),
    arrowprops=dict(arrowstyle="-", color=INK, lw=1.0, shrinkA=2.0,
                    shrinkB=5.0, connectionstyle="arc3,rad=0.25"))
panels.append(dict(ax=ax, notes=[], obstacles=[], fixed=[best_label],
                   points=np.vstack([corners, GRID_EXTENT] + final_cells)))

lay_out(panels)


def fit_height():
    """Shrink the figure until each grid cell is as tall as its chart.

    A chart keeps equal aspect and the width of its cell, so a cell taller
    than the chart leaves empty space below it.  Taking that space out of the
    figure height leaves the width of each chart, and so the scale of every
    drawing in points, unchanged.
    """
    ax = panels[0]["ax"]

    def width():
        fig.canvas.draw()
        return ax.get_position().width * fig.get_figwidth()

    # The rows differ in height and the space between them follows the mean
    # row, so the height is found by bisection: the least height at which the
    # charts keep their width.
    full = width()
    tall, short = fig.get_figheight(), 0.2 * fig.get_figheight()
    for _ in range(40):
        middle = 0.5 * (tall + short)
        fig.set_figheight(middle)
        if abs(width() - full) < 1e-5:
            tall = middle
        else:
            short = middle
        if tall - short < 1e-3:
            break
    fig.set_figheight(tall)
    width()


width_before = panels[0]["ax"].get_position().width * fig.get_figwidth()
fit_height()
assert abs(panels[0]["ax"].get_position().width * fig.get_figwidth()
           - width_before) < 1e-3, "fitting the height changed the chart width"
draw_move_arrows()

OUT.mkdir(parents=True, exist_ok=True)
# The PDF file states no creation date, so a figure that does not change writes
# the same bytes again.
fig.savefig(OUT / "survey-schematic.pdf", bbox_inches="tight",
            metadata={"CreationDate": None})
fig.savefig(OUT / "survey-schematic.png", dpi=PNG_DPI, bbox_inches="tight")
for name, (parent, niche, _cand, logl) in (("kept", FILLS),
                                            ("discarded", LOSES),
                                            ("replaces", WINS)):
    print(f"{name:9s} {parent} -> {niche}: candidate {logl:.2f}"
          + (f", elite {host[niche]:.2f}" if niche in host else ""))
print(f"gate {FLOOR:.2f} .. {BEST:.2f}; final archive {len(archive.elites)} "
      f"niches")
