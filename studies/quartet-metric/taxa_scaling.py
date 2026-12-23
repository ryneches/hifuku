"""How quartet sampling scales with the number of taxa, on GTDB RNA polymerase NJ trees.

Part 1: share of quartets changed by each NNI and each internal slide.
Part 2: per m, a chart of three NJ anchors; position error of three other NJ
trees against a reference sample, exact full-metric NNI steps, and the
fidelity of sampled steps.
"""
import itertools
import json
import sys
import time
from math import comb

import numba
import numpy as np

numba.set_num_threads(8)
from runs import GTDB_RNAPOL, new_run
import evaluate as ev
from quartet import distributions, jsd_bits, quartet_columns, sample_quartets
from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable

OUT = new_run("taxa_scaling") / "taxa_scaling.json"
R = f"{GTDB_RNAPOL}/"
ANCHORS = ["TIGR02390", "TIGR03670", "TIGR02389"]
TESTS = ["TIGR00448", "PF03874", "PF01000"]
MS_SHARE = (49, 100, 200, 400, 800, 1600)
MS_CHART = (49, 100, 200, 400, 800, 1600)
N_REF = 1 << 18
NS = (1024, 4096, 16384, 65536)
N_ORDERS = 5
NNI_PER_TREE = 40
PER_CLASS = 1500
rng = np.random.default_rng(5)

tt = TaxonTable()
full = {}
for g in ANCHORS + TESTS:
    full[g] = nj_tree(load_alignment(R + g + ".faa", tt), tt, label=g, min_occupancy=0.0)
for t in full.values():
    _set_global_leaf_indices(t, tt)
common = ev.common_taxa(list(full.values()))
perm = rng.permutation(common)
print("common taxa", len(common), {g: t.n_leaves for g, t in full.items()})


def leaf_sets(tree):
    sets = [None] * tree.n_nodes
    post, stack = [], [int(tree.root)]
    while stack:
        x = stack.pop()
        post.append(x)
        if x >= tree.n_leaves:
            stack.extend((int(tree.left_child[x]), int(tree.right_child[x])))
    for v in reversed(post):
        if v < tree.n_leaves:
            sets[v] = np.array([int(tree.global_leaf_indices[v])])
        else:
            sets[v] = np.concatenate((sets[int(tree.left_child[v])], sets[int(tree.right_child[v])]))
    return sets


def nni_groups(tree, sets, u, take_left):
    p = int(tree.parent[u])
    s = int(tree.right_child[p]) if int(tree.left_child[p]) == u else int(tree.left_child[p])
    moving = int(tree.left_child[u]) if take_left else int(tree.right_child[u])
    staying = int(tree.right_child[u]) if take_left else int(tree.left_child[u])
    A, B, C = sets[staying], sets[moving], sets[s]
    held = np.concatenate((A, B, C))
    E = np.setdiff1d(sets[tree.root], held)
    return A, B, C, E


def c2(x):
    return x * (x - 1) // 2


def s_count(a, b, c, e):
    return c2(a + b) * c2(c + e) + c2(a + c) * c2(b + e) - 2 * (c2(a) * c2(e) + a * b * c * e + c2(b) * c2(c)) + a * b * c * e


def nni_edges(tree):
    return [(u, left) for u in range(tree.n_leaves, tree.n_nodes)
            if u != tree.root and int(tree.parent[u]) != tree.root for left in (True, False)]


def q_of(m):
    return comb(m, 4)


out = {"common": int(len(common)), "shares": {}, "charts": {}}

# -- part 1 -------------------------------------------------------------------
for m in MS_SHARE:
    if m > len(common):
        continue
    keep = set(int(x) for x in perm[:m])
    rows = {"nni_total": [], "nni_type": [], "slide": []}
    for g, t in full.items():
        tr = ev.prune(t, keep)
        _set_global_leaf_indices(tr, tt)
        sets = leaf_sets(tr)
        Q = q_of(m)
        for u, left in nni_edges(tr):
            A, B, C, E = (len(x) for x in nni_groups(tr, sets, u, left))
            rows["nni_total"].append(s_count(A, B, C, E) / Q)
            rows["nni_type"].append(A * B * C * E / Q)
        for v in range(tr.n_leaves, tr.n_nodes):
            if v == tr.root:
                continue
            ab = len(sets[v])
            rows["slide"].append(c2(ab) * c2(m - ab) / Q)
    out["shares"][m] = {k: np.percentile(v, [10, 25, 50, 75, 90]).tolist() + [float(np.mean(v))]
                        for k, v in rows.items()}
    print("share", m, {k: round(out["shares"][m][k][2] * m * m, 2) for k in rows}, "(median * m^2)")
json.dump(out, open(OUT, "w"), indent=1)

# -- part 2 -------------------------------------------------------------------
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


def chart_on(anchor_cols, idx):
    P = [dist_cbar(t[idx], c[idx], c[idx].mean()) for t, c in anchor_cols]
    d2 = np.array([jsd_bits(P[0], P[1]).mean(), jsd_bits(P[0], P[2]).mean(), jsd_bits(P[1], P[2]).mean()])
    return P, d2


def place(P, d2, topo, central):
    Pt = dist_cbar(topo, central, central.mean())
    return barycentric(np.array([jsd_bits(Pt, Pa).mean() for Pa in P]), d2), Pt


def draw_class(groups, counts, n):
    cols = []
    for grp, k in zip(groups, counts):
        if k == 0:
            continue
        i = rng.integers(0, len(grp), n)
        cols.append(grp[i])
        if k == 2:
            j = rng.integers(0, len(grp) - 1, n)
            j = j + (j >= i)
            cols.append(grp[j])
    q = np.sort(np.stack(cols, axis=1), axis=1)
    return q


CLASSES = [(nA, nB, nC, nE) for nA, nB, nC, nE in itertools.product(range(3), repeat=4)
           if nA + nB + nC + nE == 4 and (((nA + nB == 2) != (nA + nC == 2)) or (nA, nB, nC, nE) == (1, 1, 1, 1))]

for m in MS_CHART:
    if m > len(common):
        continue
    t0 = time.time()
    keep = set(int(x) for x in perm[:m])
    taxa = np.array(sorted(keep), dtype=np.int64)
    trees = {}
    for g, t in full.items():
        tr = ev.prune(t, keep)
        _set_global_leaf_indices(tr, tt)
        trees[g] = tr
    Q = q_of(m)
    ref = sample_quartets(taxa, N_REF)
    R_n = len(ref)
    cols = {g: quartet_columns(tr, ref)[:2] for g, tr in trees.items()}
    acols = [cols[g] for g in ANCHORS]
    allidx = np.arange(R_n)
    Pref, d2ref = chart_on(acols, allidx)
    lam_ref = {g: place(Pref, d2ref, *cols[g])[0] for g in TESTS}
    # position error against the reference, several random orders
    errs = {N: [] for N in NS if N < R_n}
    for _ in range(N_ORDERS):
        order = rng.permutation(R_n)
        for N in errs:
            idx = np.sort(order[:N])
            P, d2 = chart_on(acols, idx)
            for g in TESTS:
                lam = place(P, d2, cols[g][0][idx], cols[g][1][idx])[0]
                errs[N].append(float(np.linalg.norm(lam - lam_ref[g])))
    # normalized by the finite population factor against the reference
    norm_err = {N: float(np.sqrt(np.mean(np.square(v))) / np.sqrt((R_n - N) / (N * (R_n - 1))))
                for N, v in errs.items()}
    # exact full-metric NNI steps
    cbarA = [c.mean() for _, c in acols]
    steps, rel_err, scale_share, phis = [], {N: [] for N in errs}, [], []
    order = rng.permutation(R_n)
    pref_charts = {N: chart_on(acols, np.sort(order[:N])) + (np.sort(order[:N]),) for N in errs}
    for g in TESTS:
        tr = trees[g]
        sets = leaf_sets(tr)
        topo_r, cen_r = cols[g]
        cbarT = cen_r.mean()
        sq_ref = np.array([jsd_bits(dist_cbar(topo_r, cen_r, cbarT), Pa).mean() for Pa in Pref])
        lam0 = barycentric(sq_ref, d2ref)
        edges = nni_edges(tr)
        pick = rng.choice(len(edges), min(NNI_PER_TREE, len(edges)), replace=False)
        for e_i in pick:
            u, left = edges[e_i]
            moved = ev.nni_at(tr, u, left)
            groups = nni_groups(tr, sets, u, left)
            sz = [len(x) for x in groups]
            el = float(tr.edge_len[u])
            gain = sum(comb(sz[0], k[0]) * comb(sz[1], k[1]) * comb(sz[2], k[2]) * comb(sz[3], k[3])
                       for k in CLASSES if (k[0] + k[2] == 2) and not (k[0] + k[1] == 2))
            lose = sum(comb(sz[0], k[0]) * comb(sz[1], k[1]) * comb(sz[2], k[2]) * comb(sz[3], k[3])
                       for k in CLASSES if (k[0] + k[1] == 2) and not (k[0] + k[2] == 2))
            cbarT2 = cbarT + el * (gain - lose) / Q
            delta = np.zeros(3)
            n_changed = 0
            for k in CLASSES:
                n_cls = comb(sz[0], k[0]) * comb(sz[1], k[1]) * comb(sz[2], k[2]) * comb(sz[3], k[3])
                if n_cls == 0:
                    continue
                n_changed += n_cls
                qs = draw_class(groups, k, min(n_cls, PER_CLASS))
                t1, c1 = quartet_columns(tr, qs)[:2]
                t2, c2_ = quartet_columns(moved, qs)[:2]
                p1, p2 = dist_cbar(t1, c1, cbarT), dist_cbar(t2, c2_, cbarT2)
                for j, (ga, cb) in enumerate(zip(ANCHORS, cbarA)):
                    ta, ca = quartet_columns(trees[ga], qs)[:2]
                    pa = dist_cbar(ta, ca, cb)
                    delta[j] += n_cls * (jsd_bits(p2, pa) - jsd_bits(p1, pa)).mean() / Q
            # the common rescale of every quartet, through c-bar
            p_old = dist_cbar(topo_r, cen_r, cbarT)
            p_new = dist_cbar(topo_r, cen_r, cbarT2)
            dscale = np.array([(jsd_bits(p_new, Pa) - jsd_bits(p_old, Pa)).mean() for Pa in Pref]) * (1 - n_changed / Q)
            lam1 = barycentric(sq_ref + delta + dscale, d2ref)
            step = lam1 - lam0
            lam1_noscale = barycentric(sq_ref + delta, d2ref)
            steps.append(float(np.linalg.norm(step)))
            scale_share.append(float(np.linalg.norm(lam1 - lam1_noscale) / max(np.linalg.norm(step), 1e-300)))
            phis.append(n_changed / Q)
            mc = quartet_columns(moved, ref)[:2]
            for N, (P, d2, idx) in pref_charts.items():
                a0 = place(P, d2, topo_r[idx], cen_r[idx])[0]
                a1 = place(P, d2, mc[0][idx], mc[1][idx])[0]
                rel_err[N].append(float(np.linalg.norm((a1 - a0) - step) / max(np.linalg.norm(step), 1e-300)))
    steps = np.array(steps)
    med = float(np.median(steps))
    entry = {
        "Q": Q, "R": R_n, "anchor_d2": d2ref.tolist(),
        "pos_err_rms": {N: float(np.sqrt(np.mean(np.square(v)))) for N, v in errs.items()},
        "norm_err_G": norm_err,
        "nni_step_q": np.percentile(steps, [10, 25, 50, 75, 90]).tolist(),
        "nni_share_q": np.percentile(phis, [10, 25, 50, 75, 90]).tolist(),
        "scale_share_median": float(np.median(scale_share)),
        "step_rel_err_median": {N: float(np.median(v)) for N, v in rel_err.items()},
        "step_rel_err_p90": {N: float(np.percentile(v, 90)) for N, v in rel_err.items()},
    }
    G = float(np.median(list(norm_err.values())))
    entry["N_for_err_eq_median_step"] = float((G / med) ** 2)
    out["charts"][m] = entry
    print("chart", m, round(time.time() - t0), "s  G", round(G, 4), "median step", f"{med:.2e}",
          "N(err=step)", f"{entry['N_for_err_eq_median_step']:.3g}", "scale share", round(entry["scale_share_median"], 3),
          "step rel err", {N: round(v, 2) for N, v in entry["step_rel_err_median"].items()})
    json.dump(out, open(OUT, "w"), indent=1)
