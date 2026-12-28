"""The figure of the quartets that one interchange changes.

A seven-taxon tree and its neighbor across one nearest-neighbor interchange.
The interchanged edge has four subtrees around it, A = {a1, a2}, B = {b},
C = {c1, c2} and E = {e1, e2}; the interchange swaps B and C, so the split
of the edge changes from AB|CE to AC|BE.  The edge is blue in the tree and
red in the neighbor; all edge lengths are kept.

Below the trees, one quartet of each group:

- a quartet with one taxon from each subtree changes its type; there are
  |A| |B| |C| |E| of them;
- a quartet that the split of the edge divides two and two before the
  interchange but not after keeps its type, and its central path loses the
  edge;
- a quartet that the split divides two and two after the interchange but not
  before keeps its type, and its central path gains the edge.

Every other quartet keeps its type and its central length.  The script reads
the type and the central length of every quartet in both trees with
hifuku.metric.quartet.quartet_columns, counts the three groups, checks that
each example belongs to its group, and stops if a quartet outside the groups
changes.

Derivation of the groups and their sizes:
docs/theory/algebra/estabrook1985comparison-endres2003metric-quartet-zero-distance.py.

    python studies/quartet-metric/draw_interchange.py --out docs/theory/figures
"""
import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from figure_style import (ACCENT, GRID, INK, INK_2, OTHER, check_and_save,
                          draw_quartet_tree, draw_tree)
from hifuku.metric import quartet as qm
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--out", required=True, type=Path,
                 help="the folder that the PDF and PNG files go to")
OUT = _ap.parse_args().out

E_LEN = 0.12
TREE = ("((((a1:0.08,a2:0.10):0.05,b:0.15):0.12,(c1:0.09,c2:0.07):0.07):0.03,"
        "(e1:0.10,e2:0.08):0.03);")
NEIGHBOR = ("((((a1:0.08,a2:0.10):0.05,(c1:0.09,c2:0.07):0.07):0.12,b:0.15):0.03,"
            "(e1:0.10,e2:0.08):0.03);")
SUBTREE = {"A": {"a1", "a2"}, "B": {"b"}, "C": {"c1", "c2"}, "E": {"e1", "e2"}}
SPLIT_BEFORE = SUBTREE["A"] | SUBTREE["B"]
SPLIT_AFTER = SUBTREE["A"] | SUBTREE["C"]
LEAVES = sorted(set().union(*SUBTREE.values()))

table = TaxonTable()
tree = read_tree(TREE, table, from_string=True)
neighbor = read_tree(NEIGHBOR, table, from_string=True)
NAME = {table.index_of(n): n for n in LEAVES}
QUARTETS = np.array(list(itertools.combinations(sorted(NAME), 4)))
top_0, central_0, _ = qm.quartet_columns(tree, QUARTETS)
top_1, central_1, _ = qm.quartet_columns(neighbor, QUARTETS)


def names_of(row):
    return [NAME[int(v)] for v in row]


def type_label(names, t):
    a, b, c, d = names
    return [(a, b, c, d), (a, c, b, d), (a, d, b, c)][int(t)]


def divides(names, split):
    return len(set(names) & split) == 2


groups = {"type": [], "loses": [], "gains": []}
for i, row in enumerate(QUARTETS):
    names = names_of(row)
    before, after = divides(names, SPLIT_BEFORE), divides(names, SPLIT_AFTER)
    changed_type = top_0[i] != top_1[i]
    changed_length = abs(central_0[i] - central_1[i]) > 1e-9
    one_each = all(len(set(names) & s) == 1 for s in SUBTREE.values())
    if one_each:
        groups["type"].append(i)
        assert changed_type and not changed_length
    elif before and after:
        # Two taxa from each side of both splits, such as {a1, a2, e1, e2}:
        # the edge stays on the central path and the type is kept.
        assert not changed_type and not changed_length
    elif before:
        groups["loses"].append(i)
        assert not changed_type and changed_length
    elif after:
        groups["gains"].append(i)
        assert not changed_type and changed_length
    elif changed_type or changed_length:
        raise SystemExit(f"quartet {names} changes outside the three groups")
product = np.prod([len(s) for s in SUBTREE.values()])
assert len(groups["type"]) == product
print(f"{len(QUARTETS)} quartets: {len(groups['type'])} change type "
      f"(|A||B||C||E| = {product}), {len(groups['loses'])} lose the edge, "
      f"{len(groups['gains'])} gain it")

EXAMPLES = [("type", ("a1", "b", "c1", "e1"), "one taxon from each subtree:\ntype changes"),
            ("loses", ("a1", "b", "c1", "c2"), "divided two and two before only:\ncentral path loses the edge"),
            ("gains", ("a1", "c1", "e1", "e2"), "divided two and two after only:\ncentral path gains the edge")]

# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.0, 5.0))


def styler(split, color):
    def style(node):
        below = {lf.taxon.label for lf in node.leaf_iter()}
        return (color, 2.4) if below == split else (INK_2, 1.6)
    return style


TREE_X0, NEXT_X0 = 0.0, 1.05
for newick, x0, split, color in ((TREE, TREE_X0, SPLIT_BEFORE, ACCENT),
                                 (NEIGHBOR, NEXT_X0, SPLIT_AFTER, OTHER)):
    drawn = draw_tree(ax, newick, x0, edge_style=styler(split, color))
    right = max(lf.x for lf in drawn.leaf_nodes()) + 0.08
    for name, members in SUBTREE.items():
        ys = [lf.y for lf in drawn.leaf_nodes() if lf.taxon.label in members]
        ax.plot([right, right], [max(ys) + 0.3, min(ys) - 0.3], color=GRID, lw=1.0)
        ax.text(right + 0.015, np.mean(ys), name, va="center", fontsize=8,
                color=INK_2)
ax.text(TREE_X0, 1.0, "tree: the edge splits AB|CE", fontsize=7.5,
        color=ACCENT, fontweight="bold")
ax.text(NEXT_X0, 1.0, "neighbor: the edge splits AC|BE", fontsize=7.5,
        color=OTHER, fontweight="bold")
ax.add_patch(FancyArrowPatch((0.62, -3.0), (0.86, -3.0), arrowstyle="-|>",
                             mutation_scale=12, color=INK_2, lw=1.2))
ax.text(0.74, -3.3, "swap B and C\nacross the edge", ha="center", va="top",
        fontsize=7, color=INK_2)
ax.axhline(-7.4, color=GRID, lw=0.6)

COL = 0.68
for k, (group, names, title) in enumerate(EXAMPLES):
    i = int(np.flatnonzero([names_of(r) == sorted(names) for r in QUARTETS])[0])
    assert i in groups[group], (names, group)
    x0 = k * COL
    ax.text(x0, -7.9, title, fontsize=7, color=INK, va="top")
    sorted_names = names_of(QUARTETS[i])
    for side, (top, central, split, color) in enumerate(
            ((top_0[i], central_0[i], SPLIT_BEFORE, ACCENT),
             (top_1[i], central_1[i], SPLIT_AFTER, OTHER))):
        on_path = divides(sorted_names, split)
        hx = x0 + 0.07 + side * 0.33
        draw_quartet_tree(ax, (hx, -10.4), (0.08, 0.7),
                          type_label(sorted_names, top),
                          color if on_path else INK_2)
        ax.text(hx + 0.04, -11.5, f"$c_q$ = {central:.2f}", ha="center",
                va="top", fontsize=7, color=color if on_path else INK_2)
    ax.add_patch(FancyArrowPatch((x0 + 0.24, -10.4), (x0 + 0.32, -10.4),
                                 arrowstyle="-|>", mutation_scale=9,
                                 color=INK_2, lw=1.0))
    ax.text(x0, -12.2, f"{len(groups[group])} of {len(QUARTETS)} quartets",
            fontsize=7, color=INK_2, va="top")
ax.set_xlim(-0.02, 3 * COL - 0.02)
ax.set_ylim(-12.8, 1.5)
ax.axis("off")
ax.set_title("the quartets that one interchange changes", loc="left",
             fontsize=8.5)

check_and_save(fig, OUT, "quartet-metric-interchange")
