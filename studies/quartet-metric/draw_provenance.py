"""The figure of where the trees and their quartet distributions come from.

(a) The trees of a survey and the two uses of each, in two regions.  The
    setup runs once, before the survey: a neighbor-joining tree is built
    from each alignment, three of them are the anchors, which fix the chart,
    and the anchors and the gene's own tree seed the archive.  The
    refinement cycle runs at every step: each later tree is a candidate, a
    move applied to a copy of the elite of a niche chosen at random.  The
    alignment enters the candidate's log-likelihood, which decides whether
    it becomes an elite.
    The quartet distributions of the candidate are computed from the tree
    alone: its topology gives the type of each sampled quartet, and its edge
    lengths give c_q, p_q and so x_q = k_F c_q / s_T.  Their distances to
    the anchors give the chart position, and so the niche.
(b) The sample size.  N quartets drawn without replacement from all
    Q = C(m, 4) quartets of m taxa give a coordinate the standard deviation
    sigma sqrt((Q - N) / (N (Q - 1))) (Section 7.3), drawn here per unit of
    sigma for several m.  For a cell side h, N_g is where the curve meets
    h / sigma; the value of h / sigma drawn is an example, not a property of
    a dataset.  QUARTET_N is the pilot size and the cap of N_g.

The relation of (b) is derived in docs/theory/algebra/
estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py.

    python studies/quartet-metric/draw_provenance.py --out docs/theory/figures
"""
import argparse
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figure_style import (ACCENT, GRID, INK, INK_2, SPOKE, SURFACE,
                          check_and_save)
from hifuku.constants import QUARTET_N

_ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--out", required=True, type=Path,
                 help="the folder that the PDF and PNG files go to")
OUT = _ap.parse_args().out

#: The numbers of taxa of the curves of (b).
TAXA = (12, 20, 49, 200)
#: The example ratio h / sigma of the cell side to the spread of a
#: coordinate over all quartets.
H_OVER_SIGMA = 0.015

fig = plt.figure(figsize=(7.0, 6.8))
grid = fig.add_gridspec(2, 1, height_ratios=[1.7, 1], hspace=0.18)
ax_a = fig.add_subplot(grid[0])
ax_b = fig.add_subplot(grid[1])


def box(ax, x, y, w, h, text, edge, face=SURFACE, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7,
            color=INK, fontweight=weight)


def arrow(ax, start, end, color=INK_2, ls="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                 color=color, lw=1.1, ls=ls, shrinkA=0, shrinkB=0))


# (a) Two regions.  The setup, along the top, runs once before the survey:
# the neighbor-joining trees and the seeds of the archive.  The refinement
# cycle, below, runs at every step: the candidate at the left, the
# likelihood lane and the metric lane, the archive at the right, and the walk
# loop along the bottom.  The alignments, at the top left, belong to neither:
# the setup reads them once, and the cycle reads them at every likelihood.
TOP, BOT, H = 2.75, 0.55, 0.8
ARC_X, ARC_W = 8.25, 1.75
SETUP_FACE = "#f1f0ec"


def region(ax, x0, y0, x1, y1, label, face, label_xy):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.0,rounding_size=0.15",
                                facecolor=face, edgecolor=SPOKE, lw=1.0, ls="--",
                                zorder=0))
    ax.text(*label_xy, label, fontsize=7.5, color=INK_2, fontweight="bold",
            va="top")


region(ax_a, 2.1, 4.35, 10.05, 5.85, "setup: once, before the survey",
       SETUP_FACE, (2.25, 5.77))
region(ax_a, -0.05, -1.3, 10.05, 3.95,
       "refinement cycle: every step of the survey", "none", (0.1, -0.92))
box(ax_a, 0.0, 4.65, 1.75, 0.65, "alignments\n(site patterns)", INK_2,
    face=SETUP_FACE)
box(ax_a, 2.6, 4.6, 2.7, 0.65, "neighbor-joining tree\nof each alignment", INK_2)
box(ax_a, 7.55, 4.6, 2.4, 0.65, "seeds: the three anchors\nand the gene's own tree",
    INK_2)
box(ax_a, 0.0, 1.55, 1.55, 0.9, "candidate $T$\ntopology and\nedge lengths", INK,
    weight="bold")
box(ax_a, 2.05, TOP, 1.6, H, "log-likelihood\n$\\ell(T)$ by the peel", INK_2)
box(ax_a, 2.05, BOT, 1.6, H, "quartet columns:\ntype, $c_q$, $p_q$", ACCENT)
box(ax_a, 4.1, BOT, 1.75, H, "$x_q = k_F\\, c_q / s_T$\n$\\pi_T(q)$ from $f(x_q)$", ACCENT)
box(ax_a, 6.3, BOT, 1.5, H, "distance to the\nthree anchors\n(NJ trees)", ACCENT)
box(ax_a, ARC_X, BOT, ARC_W, TOP + H - BOT, "archive\n\nniche: from the\nchart position\n\n"
    "elite: the highest\n$\\ell(T)$ in the niche", INK)
# The alignments feed the neighbor-joining trees and every likelihood.
arrow(ax_a, (1.75, 4.92), (2.6, 4.92))
arrow(ax_a, (1.0, 4.65), (2.45, TOP + H + 0.03))
# The neighbor-joining trees give the seeds, which fill the archive once;
# three of them are the anchors, which fix the chart.
arrow(ax_a, (5.3, 4.92), (7.55, 4.92))
arrow(ax_a, (ARC_X + ARC_W / 2, 4.6), (ARC_X + ARC_W / 2, TOP + H + 0.03))
ax_a.text(ARC_X + ARC_W / 2 - 0.1, 4.15, "fill the archive, once", ha="right",
          va="center", fontsize=7, color=INK_2)
# The candidate's two lanes.
arrow(ax_a, (1.55, 2.2), (2.05, TOP + H / 2))
arrow(ax_a, (1.55, 1.8), (2.05, BOT + H / 2))
arrow(ax_a, (3.65, TOP + H / 2), (ARC_X, TOP + H / 2))
ax_a.text(4.0, TOP + H / 2 + 0.08, "kept or not", fontsize=7, color=INK_2,
          va="bottom")
for x0, x1 in ((3.65, 4.1), (5.85, 6.3), (7.8, ARC_X)):
    arrow(ax_a, (x0, BOT + H / 2), (x1, BOT + H / 2), color=ACCENT)
ax_a.text(2.05, BOT - 0.1, "no alignment in this lane: the tree alone",
          fontsize=7, color=ACCENT, va="top")
# The walk loop, below both lanes: from the archive back to the candidate.
LOOP = -0.45
ax_a.plot([ARC_X + ARC_W / 2] * 2 + [0.78], [BOT, LOOP, LOOP], color=INK_2,
          lw=1.1)
arrow(ax_a, (0.78, LOOP), (0.78, 1.55))
ax_a.text(4.6, LOOP - 0.08, "each step: choose a niche at random, and move a copy "
          "of its elite", fontsize=7, color=INK_2, va="top", ha="center")
ax_a.set_xlim(-0.1, 10.1)
ax_a.set_ylim(-1.4, 5.95)
ax_a.axis("off")
ax_a.set_title("(a) where the trees come from, and the two uses of each", loc="left",
               fontsize=8.5)

# (b) The standard deviation of a coordinate per unit of sigma, against N.
B = 1.0 / H_OVER_SIGMA ** 2
shades = ("#bcd5f3", "#86b4ea", "#4f91df", ACCENT)
for m, color in zip(TAXA, shades):
    q = comb(m, 4)
    n = np.unique(np.geomspace(10, q, 400).astype(np.int64))
    n = n[n < q]
    error = np.sqrt((q - n) / (n * (q - 1.0)))
    ax_b.plot(n, error, color=color, lw=1.8, label=f"m = {m} taxa, Q = {q:,}")
    n_g = q * B / (B + q - 1.0)
    ax_b.plot(n_g, H_OVER_SIGMA, "o", ms=5, color=color, mec=INK, mew=0.6)
    print(f"m = {m}: Q = {q}, N_g = {n_g:.0f} at h/sigma = {H_OVER_SIGMA}")
ax_b.axhline(H_OVER_SIGMA, color=INK_2, lw=0.9, ls="--")
ax_b.text(12, H_OVER_SIGMA * 1.12, f"an example cell side, h / σ = {H_OVER_SIGMA:g}",
          fontsize=7, color=INK_2, va="bottom")
ax_b.axvline(QUARTET_N, color=INK, lw=1.0)
ax_b.text(QUARTET_N * 1.1, 0.25, f"QUARTET_N = {QUARTET_N:,}:\nthe pilot and the cap",
          fontsize=7, color=INK, va="top")
ax_b.text(560, 0.0035, "a curve ends where N = Q:\nevery quartet, no error",
          fontsize=7, color=INK_2, va="center")
ax_b.set_xscale("log")
ax_b.set_yscale("log")
ax_b.set_xlim(10, 2e5)
ax_b.set_ylim(1e-3, 0.4)
ax_b.set_xlabel("N, sampled quartets")
ax_b.set_ylabel("standard deviation of a\ncoordinate, per unit of σ")
ax_b.legend(frameon=False, fontsize=7, loc="lower left")
for side in ("top", "right"):
    ax_b.spines[side].set_visible(False)
ax_b.set_title("(b) the sample size $N_g$ of a gene (Section 7.3)", loc="left",
               fontsize=8.5)

check_and_save(fig, OUT, "quartet-metric-provenance")
