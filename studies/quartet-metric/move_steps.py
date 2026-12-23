"""Chart-step distributions of each walk move under the quartet metric.

Moves: NNI and internal/pendant slide (instrumented, so the edge is known),
SPR and global scale (library kernels).  Charts: the NCLDV survey charts with
their elites (m = 49), and GTDB RNA polymerase NJ trees pruned to m taxa with
three NJ anchors.  Steps are in barycentric units on a fixed quartet sample.
"""
import json
import sys
import time
from math import comb

import numba
import numpy as np

numba.set_num_threads(8)
import evaluate as ev
from quartet import distributions, jsd_bits, quartet_columns, sample_quartets
from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices
from hifuku.moves import branch_scale_move, spr_move
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable
from hifuku.constants import DEFAULT_SIGMA_SLIDE, DEFAULT_SCALE_WIDTH

from runs import GTDB_RNAPOL, new_run
R = f"{GTDB_RNAPOL}/"
ANCHORS = ["TIGR02390", "TIGR03670", "TIGR02389"]
TESTS = ["TIGR00448", "PF03874", "PF01000"]
MS = (49, 100, 200, 400, 800)
N_SAMPLE = 1 << 17
COUNTS = {"nni": 60, "spr": 60, "slide": 100, "scale": 15}
rng = np.random.default_rng(7)
X_STAR = ev.X_STAR


def dist_cbar(topo, central, cbar):
    return distributions(topo, X_STAR * central / cbar)


def barycentric(sq, d2):
    d12, d13, d23 = np.sqrt(d2)
    x3 = (d12 ** 2 + d13 ** 2 - d23 ** 2) / (2 * d12)
    P = np.array([[0.0, 0.0], [d12, 0.0], [x3, np.sqrt(max(d13 ** 2 - x3 ** 2, 0.0))]])
    Am = 2 * np.array([P[1] - P[0], P[2] - P[0]])
    rhs = np.array([P[j] @ P[j] - P[0] @ P[0] - (sq[j] - sq[0]) for j in (1, 2)])
    Xp = np.linalg.solve(Am, rhs)
    M = np.array([P[0] - P[2], P[1] - P[2]]).T
    return np.linalg.solve(M, Xp - P[2])


class Chart:
    def __init__(self, anchors, quartets):
        self.q = quartets
        cols = [quartet_columns(a, quartets)[:2] for a in anchors]
        self.P = [dist_cbar(t, c, c.mean()) for t, c in cols]
        self.d2 = np.array([jsd_bits(self.P[0], self.P[1]).mean(), jsd_bits(self.P[0], self.P[2]).mean(),
                            jsd_bits(self.P[1], self.P[2]).mean()])

    def place(self, tree):
        t, c = quartet_columns(tree, self.q)[:2]
        Pt = dist_cbar(t, c, c.mean())
        return barycentric(np.array([jsd_bits(Pt, Pa).mean() for Pa in self.P]), self.d2)


def subtree_sizes(tree):
    size = np.zeros(tree.n_nodes, dtype=np.int64)
    post, stack = [], [int(tree.root)]
    while stack:
        x = stack.pop()
        post.append(x)
        if x >= tree.n_leaves:
            stack.extend((int(tree.left_child[x]), int(tree.right_child[x])))
    for v in reversed(post):
        size[v] = 1 if v < tree.n_leaves else size[int(tree.left_child[v])] + size[int(tree.right_child[v])]
    return size


def c2(x):
    return x * (x - 1) // 2


def s_count(a, b, c, e):
    return c2(a + b) * c2(c + e) + c2(a + c) * c2(b + e) - 2 * (c2(a) * c2(e) + a * b * c * e + c2(b) * c2(c)) + a * b * c * e


def central_mean(tree, chart):
    return quartet_columns(tree, chart.q)[1].mean()


def moves_of(tree, chart, tt):
    """Yield (kind, moved tree, record) for one tree."""
    m = tree.n_leaves
    Q = comb(m, 4)
    size = subtree_sizes(tree)
    cbar = central_mean(tree, chart)
    nni_edges = [(u, left) for u in range(tree.n_leaves, tree.n_nodes)
                 if u != tree.root and int(tree.parent[u]) != tree.root for left in (True, False)]
    for i in rng.choice(len(nni_edges), min(COUNTS["nni"], len(nni_edges)), replace=False):
        u, left = nni_edges[i]
        p = int(tree.parent[u])
        s = int(tree.right_child[p]) if int(tree.left_child[p]) == u else int(tree.left_child[p])
        mv = int(tree.left_child[u]) if left else int(tree.right_child[u])
        st = int(tree.right_child[u]) if left else int(tree.left_child[u])
        a, b, c = int(size[st]), int(size[mv]), int(size[s])
        e = m - a - b - c
        yield "nni", ev.nni_at(tree, u, left), {"x_edge": float(tree.edge_len[u]) / cbar,
                                                "share": s_count(a, b, c, e) / Q,
                                                "type_share": a * b * c * e / Q}
    edges = [v for v in range(tree.n_nodes) if v != tree.root]
    for _ in range(COUNTS["slide"]):
        v = int(rng.choice(edges))
        el = tree.edge_len.copy()
        old = el[v]
        el[v] = abs(el[v] + rng.normal(0.0, DEFAULT_SIGMA_SLIDE))
        moved = ev._rebuilt(tree, tree.parent.copy(), tree.left_child.copy(), tree.right_child.copy(), el)
        internal = v >= tree.n_leaves
        ab = int(size[v])
        yield "slide", moved, {"internal": bool(internal), "dx": float(abs(el[v] - old)) / cbar,
                               "share": (c2(ab) * c2(m - ab) / Q) if internal else 0.0}
    for _ in range(COUNTS["spr"]):
        moved, lh = spr_move(tree, tt, rng)
        if np.isfinite(lh):
            _set_global_leaf_indices(moved, tt)
            yield "spr", moved, {}
    for _ in range(COUNTS["scale"]):
        moved, _ = branch_scale_move(tree, tt, rng, width=DEFAULT_SCALE_WIDTH)
        _set_global_leaf_indices(moved, tt)
        yield "scale", moved, {}


def run_chart(label, anchors, trees, tt, m):
    Q = comb(m, 4)
    taxa = ev.common_taxa(anchors + trees)
    chart = Chart(anchors, sample_quartets(taxa, N_SAMPLE))
    recs = []
    for tree in trees:
        lam0 = chart.place(tree)
        for kind, moved, rec in moves_of(tree, chart, tt):
            d = chart.place(moved) - lam0
            rec.update({"kind": kind, "dl1": float(d[0]), "dl2": float(d[1]), "step": float(np.hypot(*d))})
            recs.append(rec)
    return {"label": label, "m": m, "Q": Q, "N": len(chart.q), "anchor_d2": chart.d2.tolist(), "moves": recs}


out = {"charts": []}
OUT = new_run("move_steps") / "move_steps.json"

# NCLDV elites on their charts
survey, pts = ev.load_cloud()
tt0 = survey.taxon_table
index = survey.index()
for c, ch in enumerate(survey.charts):
    t0 = time.time()
    anchors = [survey.alignment(lbl).nj_tree for lbl in ch.anchors]
    for a in anchors:
        _set_global_leaf_indices(a, tt0)
    genes = sorted(set(index.filter(index["chart"] == c)["gene"].to_list()))
    trees = []
    for g in genes:
        group = [p.tree for p in pts if p.gene == g]
        trees += [group[i] for i in rng.choice(len(group), min(3, len(group)), replace=False)]
    out["charts"].append(run_chart("ncldv " + "/".join(ch.anchors), anchors, trees, tt0, 49))
    print("ncldv chart", c, round(time.time() - t0), "s", flush=True)
    json.dump(out, open(OUT, "w"))

# GTDB NJ trees, pruned
tt = TaxonTable()
full = {g: nj_tree(load_alignment(R + g + ".faa", tt), tt, label=g, min_occupancy=0.0) for g in ANCHORS + TESTS}
for t in full.values():
    _set_global_leaf_indices(t, tt)
perm = np.random.default_rng(5).permutation(ev.common_taxa(list(full.values())))
for m in MS:
    t0 = time.time()
    keep = set(int(x) for x in perm[:m])
    pr = {}
    for g, t in full.items():
        p = ev.prune(t, keep)
        _set_global_leaf_indices(p, tt)
        pr[g] = p
    out["charts"].append(run_chart(f"gtdb m={m}", [pr[g] for g in ANCHORS], [pr[g] for g in TESTS], tt, m))
    print("gtdb", m, round(time.time() - t0), "s", flush=True)
    json.dump(out, open(OUT, "w"))
