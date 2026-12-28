"""The shared style of the schematic figures of the quartet metric page.

The palette tokens are those of studies/schematic-toy.  The figure scripts of
this study import the palette, the drawing helpers for trees and quartet trees,
and :func:`check_and_save`, which reports overlapping labels and writes the PDF
and PNG files of a figure.
"""
import itertools

import dendropy
import matplotlib.pyplot as plt
import numpy as np

#: The resolution of the PNG file, as for the survey schematic.
PNG_DPI = 300

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d6d5d0"
SPOKE = "#a9a8a2"
ACCENT = "#2a78d6"
OTHER = "#d6402a"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE})


def draw_tree(ax, newick, x0, y0=0.0, edge_style=None, bold=(), label_dx=0.012):
    """Draw a rooted phylogram with its root at (x0, y0) and one leaf per row.

    ``edge_style(node)`` returns the (color, line width) of the edge above
    ``node``; the default draws every edge dark gray.  Leaves named in
    ``bold`` are labeled in bold black, the other leaves in gray.  Return
    the dendropy tree, with the drawn position of each node as node.x and
    node.y.
    """
    tree = dendropy.Tree.get(data=newick, schema="newick",
                             preserve_underscores=True)
    leaves = tree.leaf_nodes()
    for i, leaf in enumerate(leaves):
        leaf.y = y0 - i
    for node in tree.postorder_node_iter():
        if not node.is_leaf():
            node.y = np.mean([c.y for c in node.child_nodes()])
    for node in tree.preorder_node_iter():
        parent = node.parent_node
        node.x = x0 if parent is None else parent.x + node.edge.length
    for node in tree.preorder_node_iter():
        if node.parent_node is None:
            continue
        color, lw = (INK_2, 1.6) if edge_style is None else edge_style(node)
        px = node.parent_node.x
        ax.plot([px, node.x], [node.y, node.y], color=color, lw=lw,
                solid_capstyle="round")
        ax.plot([px, px], [node.parent_node.y, node.y], color=color, lw=lw,
                solid_capstyle="round")
    for leaf in leaves:
        name = leaf.taxon.label
        strong = not bold or name in bold
        ax.text(leaf.x + label_dx, leaf.y, name, va="center",
                fontweight="bold" if strong else "normal",
                color=INK if strong else INK_2)
    return tree


def draw_quartet_tree(ax, origin, size, names, color, label=None):
    """A quartet tree as an H: names[0], names[1] on the left, names[2],
    names[3] on the right, with the central path in ``color`` and an
    optional label above it."""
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
    if label:
        ax.text(x0 + w / 2, y0 + 0.25 * h, label, ha="center", va="bottom",
                color=color, fontsize=7)


def check_and_save(fig, out, name):
    """Report every pair of text labels whose boxes overlap, axes by axes,
    then write ``name``.pdf and ``name``.png to the folder ``out``."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        texts = [t for t in ax.texts if t.get_text().strip()]
        boxes = [t.get_window_extent(renderer) for t in texts]
        for (i, bi), (j, bj) in itertools.combinations(enumerate(boxes), 2):
            if bi.overlaps(bj):
                print(f"overlap in {ax.get_title()!r}: "
                      f"{texts[i].get_text()!r} and {texts[j].get_text()!r}")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=PNG_DPI, bbox_inches="tight")
    print(f"wrote {out / name}.pdf and .png")
