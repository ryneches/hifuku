"""The figure of the quality floor of the quartet metric.

A random tree T on M taxa and a related tree T_r: the same topology, each
edge length multiplied by an independent log-normal factor.  The quality of
a pair is 1 - d_shape^2 / E0, with E0 the expected squared shape distance of
two trees of unrelated topology.  The figure shows:

- the quality of T and T_r before clipping, after each of PERMUTATIONS
  uniform random relabelings of the taxa of T_r, as a histogram: the
  distribution of the quality of unrelated pairs;
- the floor q_min of the pair from hifuku.metric.quartet.quality_floor, at
  the default level QUARTET_QUALITY_DELTA, which lies sqrt((1 - delta) /
  delta) predicted standard deviations sqrt(V) / E0 above 0;
- the quality of T and T_r themselves.

Every quartet of the M taxa is used, so E0 is exact and is the same for
every relabeling.  The script prints the mean and the standard deviation of
the relabeled qualities next to the predicted standard deviation; the
prediction leaves out a remainder of the variance that the derivation names.

Derivations: docs/theory/algebra/
endres2003metric-lin1991divergence-quartet-quality-baseline.py and
hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py.

    python studies/quartet-metric/draw_quality_floor.py --out docs/theory/figures
"""
import argparse
import itertools
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figure_style import ACCENT, GRID, INK, INK_2, SPOKE, check_and_save
from hifuku.constants import QUARTET_QUALITY_DELTA
from hifuku.metric import QuartetMetric
from hifuku.metric import quartet as qm
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--out", required=True, type=Path,
                 help="the folder that the PDF and PNG files go to")
OUT = _ap.parse_args().out

#: The number of taxa; every quartet of them is used.
M = 24
#: The number of relabelings of the null distribution.
PERMUTATIONS = 400
#: The standard deviation of the log of the length factors of T_r.
JITTER = 0.4
SEED = 20261228

rng = np.random.default_rng(SEED)
NAMES = [f"t{i:02d}" for i in range(M)]


def random_tree():
    """A random rooted binary tree by random joins, as nested tuples of leaf
    indices, with an edge length for every node but the root."""
    clusters = list(range(M))
    lengths = {i: float(rng.exponential(0.10)) for i in range(M)}
    while len(clusters) > 1:
        i, j = sorted(rng.choice(len(clusters), size=2, replace=False))
        node = (clusters[i], clusters[j])
        lengths[node] = float(rng.exponential(0.04))
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)] + [node]
    return clusters[0], lengths


def newick(node, lengths, names, root=True):
    if isinstance(node, int):
        text = names[node]
    else:
        text = "(" + ",".join(newick(c, lengths, names, False) for c in node) + ")"
    return text + (";" if root else f":{lengths[node]:.6f}")


shape, lengths = random_tree()
related = {k: v * float(math.exp(rng.normal(0.0, JITTER))) for k, v in lengths.items()}

table = TaxonTable()
tree = read_tree(newick(shape, lengths, NAMES), table, from_string=True)
tree_r = read_tree(newick(shape, related, NAMES), table, from_string=True)
metric = QuartetMetric.from_anchors([tree])
taxa = sorted(int(v) for v in tree.global_leaf_indices[:tree.n_leaves])
QUARTETS = np.array(list(itertools.combinations(taxa, 4)))


def scaled(t):
    top, central, pendant = qm.quartet_columns(t, QUARTETS)
    return top, qm.scaled_lengths(central, pendant, metric.k)


top_1, x_1 = scaled(tree)
top_2, x_2 = scaled(tree_r)
e0 = qm.unrelated_baseline(x_1, x_2)
floor = qm.quality_floor(QUARTETS, M, top_1, x_1, top_2, x_2, e0)
steps = math.sqrt((1.0 - QUARTET_QUALITY_DELTA) / QUARTET_QUALITY_DELTA)
sd_predicted = floor / steps


def raw_quality(t):
    return 1.0 - metric.distance(tree, t) ** 2 / e0


q_related = raw_quality(tree_r)
null = np.empty(PERMUTATIONS)
for r in range(PERMUTATIONS):
    names = [NAMES[i] for i in rng.permutation(M)]
    relabeled = read_tree(newick(shape, related, names), table, from_string=True)
    null[r] = raw_quality(relabeled)
print(f"E0 = {e0:.6g}; quality of T and T_r = {q_related:.4f}; "
      f"floor = {floor:.4f} at delta = {QUARTET_QUALITY_DELTA:g}")
print(f"relabeled quality: mean {null.mean():.4f}, sd {null.std(ddof=1):.4f}, "
      f"max {null.max():.4f}; predicted sd sqrt(V)/E0 = {sd_predicted:.4f}")

# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.0, 2.6))
lo = min(null.min(), -3 * sd_predicted)
bins = np.linspace(lo, max(null.max(), 3 * sd_predicted), 30)
ax.hist(null, bins=bins, color=SPOKE, edgecolor="none")
grid = np.linspace(-4 * sd_predicted, 4 * sd_predicted, 200)
density = np.exp(-0.5 * (grid / sd_predicted) ** 2) / (sd_predicted * math.sqrt(2 * math.pi))
ax.plot(grid, density * PERMUTATIONS * (bins[1] - bins[0]), color=INK_2, lw=1.0,
        ls="--")
top = ax.get_ylim()[1]
ax.axvline(0.0, color=GRID, lw=0.8)
ax.axvline(floor, color=INK, lw=1.4)
ax.axvline(q_related, color=ACCENT, lw=2.0)
ax.annotate("", (floor, 0.40 * top), (0.0, 0.40 * top),
            arrowprops=dict(arrowstyle="<->", color=INK_2, lw=0.9))
ax.text(floor / 2 + 0.05, 0.43 * top,
        f"$\\sqrt{{(1-\\delta)/\\delta}}$ = {steps:.1f} predicted\n"
        f"standard deviations $\\sqrt{{V}}/E_0$",
        ha="center", va="bottom", fontsize=7, color=INK_2)
ax.text(floor, 0.95 * top, f" floor $q_\\min$ = {floor:.2f}", va="top",
        fontsize=7.5, color=INK)
ax.text(q_related, 0.95 * top, f"T and $T_r$: {q_related:.2f} ", ha="right",
        va="top", fontsize=7.5, color=ACCENT)
ax.text(3.2 * sd_predicted, 0.80 * top,
        f"bars: {PERMUTATIONS} relabelings of $T_r$\n"
        "dashed: normal, predicted spread", va="top", fontsize=7,
        color=INK_2)
ax.set_xlabel(r"quality $1 - d^2_\mathrm{shape} / E_0$, before clipping")
ax.set_yticks([])
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.set_xlim(lo, 1.0)
ax.set_title("the quality of unrelated pairs and the floor", loc="left",
             fontsize=8.5)

check_and_save(fig, OUT, "quartet-metric-quality-floor")
