"""The figure of the trees that the quartet metric cannot tell apart.

Three six-taxon trees of one topology, at shape distance zero from each other
on every quartet of their taxa:

- T, the reference tree;
- T', the leaf edges of T with their lengths moved among the leaves and
  their total kept;
- T'', the internal edges of T multiplied by LAMBDA, and every leaf edge
  lengthened by the one amount that multiplies s_T by LAMBDA too.

Internal edges are drawn in blue, because the distance reads them through
the scaled lengths x_q = k_F c_q / s_T, and leaf edges in gray, because it
reads them only through s_T.  On every quartet of the taxa, each leaf lies in
the same share 4/n of the quartets, so s_T weights every leaf edge alike.
The script computes s_T, the shape distance from T and the rate term
H^2 with T of each tree with hifuku.metric, with T as the one anchor of its
framework, and stops if a shape distance is not zero to rounding.

Derivation of the families of trees at distance zero:
docs/theory/algebra/estabrook1985comparison-endres2003metric-quartet-zero-distance.py.

    python studies/quartet-metric/draw_zero_distance.py --out docs/theory/figures
"""
import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figure_style import ACCENT, GRID, INK, INK_2, check_and_save, draw_tree
from hifuku.metric import QuartetMetric
from hifuku.metric import quartet as qm
from hifuku.metric import quartet_reference as qr
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--out", required=True, type=Path,
                 help="the folder that the PDF and PNG files go to")
OUT = _ap.parse_args().out

#: The factor of the internal edges of T''.
LAMBDA = 1.5
#: The largest shape distance that counts as zero: rounding only.
ZERO = 1e-6

LEAVES = "abcdef"
TEMPLATE = ("(((a:{a},b:{b}):{i0},c:{c}):{i1},"
            "((d:{d},e:{e}):{i2},f:{f}):{i3});")
INTERNAL = {"i0": 0.08, "i1": 0.06, "i2": 0.09, "i3": 0.04}
LEAF = {"a": 0.10, "b": 0.18, "c": 0.12, "d": 0.07, "e": 0.15, "f": 0.11}
MOVED = {"a": 0.16, "b": 0.12, "c": 0.06, "d": 0.13, "e": 0.09, "f": 0.17}
assert abs(sum(MOVED.values()) - sum(LEAF.values())) < 1e-12


def newick(leaf, internal):
    return TEMPLATE.format(**{k: f"{v:.6f}" for k, v in {**leaf, **internal}.items()})


table = TaxonTable()


def hifuku_tree(text):
    return read_tree(text, table, from_string=True)


T = hifuku_tree(newick(LEAF, INTERNAL))
taxa = sorted(int(v) for v in T.global_leaf_indices[:T.n_leaves])
QUARTETS = np.array(list(itertools.combinations(taxa, 4)))


def mean_length(tree):
    _, central, pendant = qm.quartet_columns(tree, QUARTETS)
    return float(np.mean(central + pendant))


# s_T is linear in the edge lengths, so adding one amount to every leaf edge
# changes it in proportion to that amount; two evaluations fix the amount.
scaled_internal = {k: LAMBDA * v for k, v in INTERNAL.items()}
s_ref = mean_length(T)
s_0 = mean_length(hifuku_tree(newick(LEAF, scaled_internal)))
s_1 = mean_length(hifuku_tree(newick({k: v + 1.0 for k, v in LEAF.items()},
                                     scaled_internal)))
added = (LAMBDA * s_ref - s_0) / (s_1 - s_0)
LONGER = {k: v + added for k, v in LEAF.items()}

trees = [("T", newick(LEAF, INTERNAL), "the reference tree"),
         ("T'", newick(MOVED, INTERNAL), "leaf lengths moved,\ntheir total kept"),
         ("T''", newick(LONGER, scaled_internal),
          f"internal edges × {LAMBDA:g},\nevery leaf edge + {added:.3f}")]
metric = QuartetMetric.from_anchors([T])
rows = []
for name, text, _ in trees:
    tree = hifuku_tree(text)
    d_shape = metric.distance(T, tree)
    s = mean_length(tree)
    rows.append((d_shape, s, qr.rate_term(s_ref, s)))
    print(f"{name}: s_T = {s:.6g}, d_shape from T = {d_shape:.3g}, "
          f"H^2 with T = {qr.rate_term(s_ref, s):.6g}")
    if d_shape > ZERO:
        raise SystemExit(f"{name} is at shape distance {d_shape:.3g} from T")

# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.0, 2.7))


def edge_style(node):
    return (INK_2, 1.6) if node.is_leaf() else (ACCENT, 2.4)


GAP = 0.62
for i, ((name, text, note), (d_shape, s, h2)) in enumerate(zip(trees, rows)):
    x0 = i * GAP
    draw_tree(ax, text, x0, edge_style=edge_style, label_dx=0.01)
    ax.text(x0, 1.0, name, fontsize=8.5, fontweight="bold", color=INK)
    ax.text(x0 + 0.06, 1.0, note, fontsize=7, color=INK_2, va="bottom")
    ax.text(x0, -5.8, f"$s_T$ = {s:.3f}\n"
            + ("" if i == 0 else f"$d_\\mathrm{{shape}}$ from T = 0\n"
               f"$H^2$ with T = {h2:.3f}"),
            fontsize=7, color=INK, va="top")
ax.plot([0.0, 0.035], [-8.9, -8.9], color=ACCENT, lw=2.4)
ax.text(0.045, -8.9, r"internal edge: read through $x_q = k_F\, c_q / s_T$",
        va="center", fontsize=7, color=INK)
ax.plot([GAP * 1.35, GAP * 1.35 + 0.035], [-8.9, -8.9], color=INK_2, lw=1.6)
ax.text(GAP * 1.35 + 0.045, -8.9, r"leaf edge: read only through $s_T$",
        va="center", fontsize=7, color=INK)
ax.axhline(-8.2, color=GRID, lw=0.6)
ax.set_xlim(-0.02, 3 * GAP)
ax.set_ylim(-9.4, 1.9)
ax.axis("off")
ax.set_title("three trees at shape distance zero", loc="left", fontsize=8.5)

check_and_save(fig, OUT, "quartet-metric-zero-distance")
