"""The tree-scaled form under two denominators: mean central length and mean total length.

Each quartet gets x = k * c / D.  With D = cbar, the mean central length over
the quartets held, a uniform shrink of the internal edges leaves every x
unchanged.  With D = sbar, the mean of central + pendant length, x is still
invariant to a global rescaling of the tree, and a shrink of the internal
edges takes every quartet toward the uniform distribution.

The script uses the 600 elites, the quartet sample and the random pairs of
compare_forms.py.  It reports the ratio cbar/sbar over the trees, the
distribution of x, and for each variant the same-type share of the squared
distance, the ordination faithfulness and the Spearman correlation with
branch score.  It then shrinks the internal edges of three elites and
reports the distance to the original tree and to the star tree.
"""
import copy
import json

import numba
import numpy as np
from scipy.stats import spearmanr

numba.set_num_threads(8)
from runs import new_run
import evaluate as ev
from hifuku.ordination import mds, faithfulness

survey, pts = ev.load_cloud()
sel = ev.stratified(pts, 60, seed=0)
trees = [p.tree for p in sel]
genes = np.array([p.gene for p in sel])
taxa = ev.all_taxa(trees)
Q = ev.sample_quartets(taxa, 4096, salt=0)
n = len(trees)

# The random draws of compare_forms.py, repeated so that the pairs match:
# the null-tree indices, one label permutation per null tree, then the pairs.
rng = np.random.default_rng(1)
idx = rng.choice(n, size=200, replace=False)
for i in idx:
    rng.permutation(trees[i].n_leaves)
pairs = rng.choice(n, size=(4000, 2))
pairs = pairs[pairs[:, 0] != pairs[:, 1]]

topo, central, pendant, held = ev.tree_columns(trees, Q)
cbar = ev.mean_over_held(central, held)
sbar = ev.mean_over_held(central + pendant, held)
ratio = cbar / sbar
K_TOTAL = ev.X_STAR * float(np.median(sbar / cbar))

variants = {
    "D=cbar k=x*": (ev.X_STAR, None),
    "D=sbar k=x*": (ev.X_STAR, pendant),
    "D=sbar k=x*med(sbar/cbar)": (K_TOTAL, pendant),
    "D=sbar k=4x*med(sbar/cbar)": (4.0 * K_TOTAL, pendant),
    "D=sbar k=x*med(sbar/cbar)/4": (0.25 * K_TOTAL, pendant),
}


def same_type_share_jsd(P):
    H = ev.entropies_bits(P)
    same = tot = 0.0
    for i, j in pairs:
        M = 0.5 * (P[i] + P[j])
        v = np.maximum(ev.entropies_bits(M) - 0.5 * (H[i] + H[j]), 0.0)
        s = (topo[i] == topo[j]) & (topo[i] >= 0)
        same += v[s].sum(); tot += v.sum()
    return same / tot


def quantiles(v):
    return np.round(np.percentile(v, [0, 25, 50, 75, 100]), 4).tolist()


iu = np.triu_indices(n, 1)
DB = ev.branch_score_matrix(trees)
out = {"n": n, "N": len(Q), "k_total": K_TOTAL,
       "cbar_over_sbar_min_q25_q50_q75_max": quantiles(ratio),
       "median_sbar_over_cbar": float(np.median(sbar / cbar)),
       "variants": {}}
for name, (k, pend) in variants.items():
    D = cbar if pend is None else sbar
    x = (k * central / D[:, None])[held]
    P = ev.scaled_distributions(topo, central, held, k, pendant=pend)
    Dq = ev.quartet_matrix(P)
    np.fill_diagonal(Dq, 0.0)
    f = faithfulness(Dq, mds(Dq, dim=2), k=15)
    out["variants"][name] = {
        "k": k,
        "x_min_q25_q50_q75_max": quantiles(x),
        "x_share_below_0.5": round(float(np.mean(x < 0.5)), 4),
        "x_share_above_5": round(float(np.mean(x > 5.0)), 4),
        "same_type_share": round(float(same_type_share_jsd(P)), 4),
        "trust": round(f.trustworthiness, 4), "cont": round(f.continuity, 4),
        "spearman_vs_bs": round(float(spearmanr(Dq[iu], DB[iu]).statistic), 4),
        "d_q05_q50_q95": np.round(np.percentile(Dq[iu], [5, 50, 95]), 4).tolist(),
    }


# Shrink the internal edges of three elites.  An edge is internal when the
# node below it is internal.  At a root with a leaf child, the edge of the
# other child is part of that leaf's pendant edge, so it does not shrink.
def shrunk(tree, t):
    t2 = copy.deepcopy(tree)
    e = t2.edge_len.copy()
    root = int(tree.root)
    kids = (int(tree.left_child[root]), int(tree.right_child[root]))
    for v in range(tree.n_leaves, tree.n_nodes):
        if v == root:
            continue
        if v in kids and min(kids) < tree.n_leaves:
            continue
        e[v] *= t
    t2.edge_len = e
    return t2


TS = (1.0, 0.1, 0.01, 0.001, 0.0)
continuity = {}
for i in (0, n // 3, 2 * n // 3):
    family = [shrunk(trees[i], t) for t in TS]
    tp, ce, pe, he = ev.tree_columns([trees[i]] + family, Q)
    row = {"gene": str(genes[i])}
    for name, k, pend in (("D=cbar k=x*", ev.X_STAR, None),
                          ("D=sbar k=x*med(sbar/cbar)", K_TOTAL, pe)):
        Dq = ev.quartet_matrix(ev.scaled_distributions(tp, ce, he, k, pendant=pend))
        row[name] = {"t": list(TS),
                     "d_to_original": np.round(Dq[0, 1:], 5).tolist(),
                     "d_to_star": np.round(Dq[1:, -1], 5).tolist()}
    continuity[f"tree_{i}"] = row
out["continuity"] = continuity

RUN = new_run("scale_denominator")
json.dump(out, open(RUN / "results.json", "w"), indent=1)

print(f"median sbar/cbar = {out['median_sbar_over_cbar']:.4g}, k_total = {K_TOTAL:.4g}")
print("cbar/sbar min q25 q50 q75 max:", out["cbar_over_sbar_min_q25_q50_q75_max"])
print(f"{'variant':32s} {'k':>7s} {'share':>6s} {'trust':>6s} {'cont':>6s} {'rho':>6s}  x q25 q50 q75")
for name, r in out["variants"].items():
    print(f"{name:32s} {r['k']:7.3f} {r['same_type_share']:6.3f} {r['trust']:6.3f} "
          f"{r['cont']:6.3f} {r['spearman_vs_bs']:6.3f}  {r['x_min_q25_q50_q75_max'][1:4]}")
for key, row in continuity.items():
    print(key, row["gene"])
    for name in ("D=cbar k=x*", "D=sbar k=x*med(sbar/cbar)"):
        print(f"  {name:28s} to original {row[name]['d_to_original']}  to star {row[name]['d_to_star']}")
print(RUN)
