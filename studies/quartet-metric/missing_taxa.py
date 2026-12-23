"""Coverage test: per-chart shared taxa (a) against missing taxa read as unresolved (b).

The full trees hold all 49 taxa.  Each gene loses a set of taxa, by random
dropout or by a copy of the GTDB archaeal presence pattern.  The truth is the
tree-scaled distance on the full trees.  Each option estimates it from the
pruned trees.
"""
import json
import sys
import time

import numba
import numpy as np
from scipy.stats import spearmanr

numba.set_num_threads(8)
from runs import new_run
import evaluate as ev

N_Q = 4096
K_NN = 10

survey, pts = ev.load_cloud()
sel = ev.stratified(pts, 30, seed=2)
trees = [p.tree for p in sel]
genes = np.array([p.gene for p in sel])
gene_list = sorted(set(genes))
n = len(trees)
taxa = ev.all_taxa(trees)

# The genes of each chart: its three anchors and the genes surveyed on it.
index = survey.index()
charts = []
for c, chart in enumerate(survey.charts):
    surveyed = set(index.filter(index["chart"] == c)["gene"].to_list())
    charts.append(sorted(set(chart) | surveyed) if not hasattr(chart, "anchors")
                  else sorted(set(chart.anchors) | surveyed))
print("charts", charts)


def scaled_d2(tree_list, quartets):
    topo, central, pendant, held = ev.tree_columns(tree_list, quartets)
    P = ev.scaled_distributions(topo, central, held)
    return ev._jsd_matrix(np.ascontiguousarray(P), ev.entropies_bits(P)), topo, held, P


t0 = time.time()
Q_all = ev.sample_quartets(taxa, N_Q, salt=0)
D2_true, _, _, _ = scaled_d2(trees, Q_all)
print("truth", round(time.time() - t0, 1), "s")
D_true = np.sqrt(D2_true)


def knn_overlap(D_est, D_ref, rows):
    sub_e = D_est[np.ix_(rows, rows)]
    sub_r = D_ref[np.ix_(rows, rows)]
    k = min(K_NN, len(rows) - 1)
    out = []
    for i in range(len(rows)):
        e = np.argsort(np.where(np.arange(len(rows)) == i, np.inf, sub_e[i]))[:k]
        r = np.argsort(np.where(np.arange(len(rows)) == i, np.inf, sub_r[i]))[:k]
        out.append(len(set(e) & set(r)) / k)
    return float(np.mean(out))


def pair_stats(D_est, rows):
    iu = np.triu_indices(len(rows), 1)
    e = D_est[np.ix_(rows, rows)][iu]
    t = D_true[np.ix_(rows, rows)][iu]
    return {
        "spearman": float(spearmanr(e, t).statistic),
        "median_rel_err": float(np.median(np.abs(e - t) / t)),
        "median_ratio": float(np.median(e / t)),
        "knn_overlap": knn_overlap(D_est, D_true, rows),
    }


def evaluate_pattern(keep):
    pruned = [ev.prune(t, keep[g]) for t, g in zip(trees, genes)]
    result = {"occupancy": float(np.mean([len(keep[g]) / len(taxa) for g in gene_list]))}

    # (b): one fixed sample on all taxa; a missing taxon makes the quartet uniform.
    D2_b, topo_b, held_b, P_b = scaled_d2(pruned, Q_all)
    D_b = np.sqrt(D2_b)
    # Share of d^2 from quartets held by exactly one tree, on random pairs.
    rng = np.random.default_rng(5)
    H = ev.entropies_bits(P_b)
    cov = tot = 0.0
    for _ in range(3000):
        i, j = rng.choice(n, 2, replace=False)
        v = np.maximum(ev.entropies_bits(0.5 * (P_b[i] + P_b[j])) - 0.5 * (H[i] + H[j]), 0.0)
        one = held_b[i] ^ held_b[j]
        cov += v[one].sum(); tot += v.sum()
    result["b_coverage_share"] = cov / tot

    per_chart = []
    for cg in charts:
        rows = np.flatnonzero(np.isin(genes, cg))
        shared = set(taxa.tolist())
        for g in cg:
            shared &= keep[g]
        entry = {"genes": cg, "shared_taxa": len(shared)}
        entry["b"] = pair_stats(D_b, rows)
        if len(shared) >= 8:
            Q_c = ev.sample_quartets(np.array(sorted(shared)), N_Q, salt=0)
            sub = [pruned[r] for r in rows]
            D2_a, _, _, _ = scaled_d2(sub, Q_c)
            D_a = np.zeros((n, n))
            D_a[np.ix_(rows, rows)] = np.sqrt(D2_a)
            entry["a"] = pair_stats(D_a, rows)
        else:
            entry["a"] = None
        per_chart.append(entry)
    result["charts"] = per_chart
    result["b_all_pairs"] = pair_stats(D_b, np.arange(n))
    return result


results = {"n_trees": n, "n_quartets": N_Q, "random": {}, "gtdb": []}
rng = np.random.default_rng(11)
for frac in (0.05, 0.1, 0.2, 0.3):
    keep = ev.random_pattern(gene_list, taxa, frac, rng)
    t0 = time.time()
    results["random"][str(frac)] = evaluate_pattern(keep)
    print("random", frac, round(time.time() - t0, 1), "s")
presence = ev.gtdb_presence()
for rep in range(4):
    keep = ev.gtdb_pattern(gene_list, taxa, presence, rng)
    t0 = time.time()
    results["gtdb"].append(evaluate_pattern(keep))
    print("gtdb", rep, round(time.time() - t0, 1), "s")

json.dump(results, open(new_run("missing_taxa") / "missing_taxa.json", "w"), indent=1)
