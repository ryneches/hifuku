"""Side-by-side: count form, tree-scaled form, Poisson-count form, rate term, branch score."""
import copy
import json
import sys
import time

import numba
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score

numba.set_num_threads(8)
from runs import new_run
import evaluate as ev
from quartet import distributions
from hifuku.ordination import mds, faithfulness
from hifuku.fidelity import mst_extension

survey, pts = ev.load_cloud()
L = ev.alignment_lengths(survey)
sel = ev.stratified(pts, 60, seed=0)
trees = [p.tree for p in sel]
genes = np.array([p.gene for p in sel])
Lv = np.array([L[g] for g in genes], dtype=float)
taxa = ev.all_taxa(trees)
Q = ev.sample_quartets(taxa, 4096, salt=0)
n = len(trees)

# Label-shuffled null trees.
rng = np.random.default_rng(1)


def permuted(tree):
    t2 = copy.deepcopy(tree)
    k = tree.n_leaves
    perm = rng.permutation(k)
    t2.global_leaf_indices = tree.global_leaf_indices.copy()
    t2.global_leaf_indices[:k] = tree.global_leaf_indices[:k][perm]
    t2.names = list(tree.names)
    for i in range(k):
        t2.names[i] = tree.names[perm[i]]
    return t2


m = 200
idx = rng.choice(n, size=m, replace=False)
null_trees = [permuted(trees[i]) for i in idx]

t0 = time.time()
topo, central, pendant, held = ev.tree_columns(trees + null_trees, Q)
print("columns", round(time.time() - t0, 1), "s")
Lall = np.concatenate([Lv, Lv[idx]])
nn = n + m


def jsd_from_distributions(P):
    return ev._jsd_matrix(np.ascontiguousarray(P), ev.entropies_bits(P))


def counts_distributions():
    x = central * Lall[:, None]
    return np.stack([distributions(topo[i], x[i]) for i in range(nn)])


D2 = {}
timing = {}
t0 = time.time(); D2["count f(cL)"] = jsd_from_distributions(counts_distributions()); timing["count f(cL)"] = time.time() - t0
for mult, name in ((0.25, "scaled x*/4"), (1.0, "scaled x*"), (4.0, "scaled 4x*")):
    t0 = time.time()
    D2[name] = jsd_from_distributions(ev.scaled_distributions(topo, central, held, mult * ev.X_STAR))
    timing[name] = time.time() - t0
t0 = time.time()
D2["poisson cL"] = ev.poisson_matrix(topo, central * Lall[:, None]) ** 2
timing["poisson cL"] = time.time() - t0
rate_s = ev.mean_over_held(central + pendant, held)
H2 = ev.rate_matrix(rate_s)
D2["rate only"] = H2
for rho in (0.1, 0.3, 0.5):
    D2[f"scaled x* + rate {rho}"] = (1 - rho) * D2["scaled x*"] + rho * H2
t0 = time.time()
D2["branch score"] = ev.branch_score_matrix(trees + null_trees) ** 2
timing["branch score"] = time.time() - t0

# Share of d^2 from quartets of the same type in both trees, on random pairs.
pairs = rng.choice(n, size=(4000, 2))
pairs = pairs[pairs[:, 0] != pairs[:, 1]]


def same_type_share_jsd(P):
    H = ev.entropies_bits(P)
    same = tot = 0.0
    for i, j in pairs:
        M = 0.5 * (P[i] + P[j])
        v = np.maximum(ev.entropies_bits(M) - 0.5 * (H[i] + H[j]), 0.0)
        s = (topo[i] == topo[j]) & (topo[i] >= 0)
        same += v[s].sum(); tot += v.sum()
    return same / tot


@numba.njit
def _same_share_poisson(topo, x, pairs, deltas, table):
    same = 0.0
    tot = 0.0
    for r in range(pairs.shape[0]):
        i = pairs[r, 0]; j = pairs[r, 1]
        for q in range(x.shape[1]):
            if topo[i, q] == topo[j, q] and topo[i, q] >= 0:
                v = ev._poisson_jsd_bits(x[i, q], x[j, q], deltas, table)
                same += v; tot += v
            elif topo[i, q] < 0 or topo[j, q] < 0:
                tot += ev._poisson_jsd_bits(x[i, q], x[j, q], deltas, table)
            else:
                a = np.exp(-x[i, q]); b = np.exp(-x[j, q])
                k = 0.0
                if a > 0.0:
                    k += 0.5 * a * np.log(2.0 * a / (a + b))
                if b > 0.0:
                    k += 0.5 * b * np.log(2.0 * b / (a + b))
                tot += 1.0 - 0.5 * (a + b) + k / np.log(2.0)
    return same / tot


share = {
    "count f(cL)": same_type_share_jsd(counts_distributions()),
    "scaled x*/4": same_type_share_jsd(ev.scaled_distributions(topo, central, held, 0.25 * ev.X_STAR)),
    "scaled x*": same_type_share_jsd(ev.scaled_distributions(topo, central, held, ev.X_STAR)),
    "scaled 4x*": same_type_share_jsd(ev.scaled_distributions(topo, central, held, 4 * ev.X_STAR)),
    "poisson cL": _same_share_poisson(topo, central * Lall[:, None], pairs, ev._DELTAS, ev._NORMAL_JSD),
}

iu = np.triu_indices(n, 1)
same_gene = genes[iu[0]] == genes[iu[1]]
DB = np.sqrt(D2["branch score"][:n, :n])
out = {"n": n, "N": len(Q), "timing_s": timing}
for name, M2 in D2.items():
    D = np.sqrt(np.maximum(M2[:n, :n], 0.0))
    np.fill_diagonal(D, 0.0)
    null = np.sqrt(np.maximum(M2[np.ix_(idx, np.arange(n, nn))], 0.0))
    null = null[~np.eye(m, dtype=bool)]
    d = D[iu]
    X = mds(D, dim=2)
    V = mds(D, dim=n - 1)
    f = faithfulness(D, X, k=15)
    within_rho = []
    for g in np.unique(genes):
        s = genes == g
        jj = np.triu_indices(s.sum(), 1)
        within_rho.append(spearmanr(D[np.ix_(s, s)][jj], DB[np.ix_(s, s)][jj]).statistic)
    out[name] = {
        "d_q05_q50_q95": np.round(np.percentile(d, [5, 50, 95]), 4).tolist(),
        "null_median": round(float(np.median(null)), 4),
        "pairs_at_null_q05": round(float(np.mean(d >= np.percentile(null, 5))), 4),
        "same_type_share": round(float(share[name]), 4) if name in share else None,
        "trust": round(f.trustworthiness, 4), "cont": round(f.continuity, 4),
        "mst_ext": round(float(mst_extension(V, X)), 3),
        "silhouette_gene": round(float(silhouette_score(D, genes, metric="precomputed")), 4),
        "within_median": round(float(np.median(d[same_gene])), 4),
        "between_median": round(float(np.median(d[~same_gene])), 4),
        "spearman_vs_bs": round(float(spearmanr(d, DB[iu]).statistic), 4),
        "within_gene_spearman_vs_bs_median": round(float(np.median(within_rho)), 4),
    }
rates = {g: round(float(np.median(rate_s[:n][genes == g])), 4) for g in np.unique(genes)}
out["rate_stat_by_gene"] = rates
RUN = new_run("compare_forms")
json.dump(out, open(RUN / "compare_forms.json", "w"), indent=1)
np.savez(RUN / "compare_forms.npz", genes=genes,
         **{k.replace(" ", "_"): v[:n, :n] for k, v in D2.items()})
print(json.dumps(out, indent=1))
