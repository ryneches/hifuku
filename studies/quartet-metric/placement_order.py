"""Chart placement with the quartet metric: position error and move steps against N.

Two quartet orders: a uniform random order of all quartets, and a random order
of the quartets on which the chart's anchors do not all have one type.  The
reference is the position on all quartets.
"""
import json
import sys
import time

import numba
import numpy as np

numba.set_num_threads(8)
from runs import new_run
import evaluate as ev
from quartet import distributions, jsd_bits
from hifuku.archive import _set_global_leaf_indices

NS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
PER_GENE = 8
N_SLIDES = 20
SIGMA_SLIDE = 0.01

survey, pts = ev.load_cloud()
tt = survey.taxon_table
index = survey.index()
rng = np.random.default_rng(12)

taxa = ev.all_taxa([pts[0].tree])
Q = ev.sample_quartets(taxa, 10 ** 7)
NQ = len(Q)


def columns(tree):
    from quartet import quartet_columns
    t, c, _ = quartet_columns(tree, Q)
    return t, c


def dists(topo, central, idx):
    c = central[idx]
    cbar = c.mean()
    x = ev.X_STAR * c / cbar if cbar > 0 else np.zeros_like(c)
    return distributions(topo[idx], x)


def barycentric(sq, d2_anchor):
    d12, d13, d23 = np.sqrt(d2_anchor)
    x3 = (d12 ** 2 + d13 ** 2 - d23 ** 2) / (2 * d12)
    P = np.array([[0.0, 0.0], [d12, 0.0], [x3, np.sqrt(max(d13 ** 2 - x3 ** 2, 0.0))]])
    A = 2 * np.array([P[1] - P[0], P[2] - P[0]])
    rhs = np.array([P[j] @ P[j] - P[0] @ P[0] - (sq[j] - sq[0]) for j in (1, 2)])
    X = np.linalg.solve(A, rhs)
    M = np.array([P[0] - P[2], P[1] - P[2]]).T
    return np.linalg.solve(M, X - P[2])


class Chart:
    def __init__(self, anchor_cols, idx):
        self.idx = idx
        self.P = [dists(t, c, idx) for t, c in anchor_cols]
        self.d2 = np.array([jsd_bits(self.P[0], self.P[1]).mean(),
                            jsd_bits(self.P[0], self.P[2]).mean(),
                            jsd_bits(self.P[1], self.P[2]).mean()])

    def place(self, topo, central):
        Pt = dists(topo, central, self.idx)
        sq = np.array([jsd_bits(Pt, Pa).mean() for Pa in self.P])
        return barycentric(sq, self.d2)


out = {"n_quartets": NQ, "charts": []}
OUT = new_run("placement_order") / "placement_order.json"
for c, chart in enumerate(survey.charts):
    t0 = time.time()
    anchors = [survey.alignment(lbl).nj_tree for lbl in chart.anchors]
    for a in anchors:
        _set_global_leaf_indices(a, tt)
    acols = [columns(a) for a in anchors]
    types = np.stack([t for t, _ in acols])
    discordant = np.flatnonzero(~((types[0] == types[1]) & (types[1] == types[2])))
    order_uniform = rng.permutation(NQ)
    order_disc = discordant[rng.permutation(len(discordant))]

    exact = Chart(acols, np.arange(NQ))
    charts = {("uniform", N): Chart(acols, np.sort(order_uniform[:N])) for N in NS}
    charts.update({("discordant", N): Chart(acols, np.sort(order_disc[:N]))
                   for N in NS if N <= len(discordant)})

    genes = sorted(set(index.filter(index["chart"] == c)["gene"].to_list()))
    trees = []
    for g in genes:
        group = [p.tree for p in pts if p.gene == g]
        trees += [group[i] for i in rng.choice(len(group), min(PER_GENE, len(group)), replace=False)]

    err = {k: [] for k in charts}
    steps_exact = {"nni": [], "slide": []}
    steps = {k: {"nni": [], "slide": []} for k in charts}
    visible = {k: [] for k in charts}
    for tree in trees:
        tc = columns(tree)
        lam0 = exact.place(*tc)
        lam_k = {k: ch.place(*tc) for k, ch in charts.items()}
        for k in charts:
            err[k].append(float(np.linalg.norm(lam_k[k] - lam0)))
        moves = []
        for u in range(tree.n_leaves, tree.n_nodes):
            if u != tree.root and int(tree.parent[u]) != tree.root:
                for left in (True, False):
                    moves.append(("nni", ev.nni_at(tree, u, left)))
        eligible = [v for v in range(tree.n_nodes) if v != tree.root]
        for _ in range(N_SLIDES):
            v = int(rng.choice(eligible))
            el = tree.edge_len.copy()
            el[v] = abs(el[v] + rng.normal(0.0, SIGMA_SLIDE))
            moves.append(("slide", ev._rebuilt(tree, tree.parent.copy(), tree.left_child.copy(),
                                               tree.right_child.copy(), el)))
        for kind, moved in moves:
            mc = columns(moved)
            steps_exact[kind].append(float(np.linalg.norm(exact.place(*mc) - lam0)))
            for k, ch in charts.items():
                steps[k][kind].append(float(np.linalg.norm(ch.place(*mc) - lam_k[k])))
                if kind == "nni":
                    visible[k].append(bool(np.any(mc[0][ch.idx] != tc[0][ch.idx])))
    se_nni = np.array(steps_exact["nni"])
    med_nni = float(np.median(se_nni))
    entry = {"chart": list(chart.anchors), "genes": genes, "trees": len(trees),
             "discordant_fraction": len(discordant) / NQ,
             "exact_step_nni_q": np.percentile(se_nni, [10, 25, 50, 75, 90]).tolist(),
             "exact_step_slide_q": np.percentile(steps_exact["slide"], [10, 25, 50, 75, 90]).tolist(),
             "orders": {}}
    for (order, N) in charts:
        s = np.array(steps[(order, N)]["nni"])
        entry["orders"][f"{order} {N}"] = {
            "pos_err_median_over_med_nni_step": float(np.median(err[(order, N)]) / med_nni),
            "pos_err_p90_over_med_nni_step": float(np.percentile(err[(order, N)], 90) / med_nni),
            "nni_visible": float(np.mean(visible[(order, N)])),
            "nni_step_corr": float(np.corrcoef(s, se_nni)[0, 1]),
            "nni_step_median_ratio": float(np.median(s) / med_nni),
        }
    out["charts"].append(entry)
    print(c, chart.anchors, round(time.time() - t0), "s", "discordant", round(entry["discordant_fraction"], 3))
    json.dump(out, open(OUT, "w"), indent=1)
