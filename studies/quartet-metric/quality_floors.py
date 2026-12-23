"""Three floors of the quartet quality, compared on the same pairs of trees.

The quality of a pair of trees is 1 - d_shape^2 / E0.  A floor refuses a pair
whose quality an unrelated pair could reach.  Unrelated pairs are made by a
uniform random permutation of the taxon labels of the second tree (a
shuffle).  The declared level is DELTA: a floor should pass at most a share
DELTA of the shuffled pairs.

1. Shuffle test.  The floor of a pair is the (1 - DELTA) percentile of the
   quality of R_SHUFFLES shuffles of that pair.  E0 is recomputed for each
   shuffle.  The script also records the floor with the E0 of the pair
   reused for every shuffle, and the difference.
2. Cantelli.  q_min = sqrt((1 - DELTA)/DELTA) sqrt(V) / E0.
3. Normal.  q_min = z_(1 - DELTA) sqrt(V) / E0.

For 2 and 3, V = V_pair + V_quartet from docs/theory/algebra/
hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py, at
R = 0 (the parts that the derivation does not fix are left out).  V_pair is
(9/8) tr(Delta' M1 Delta M2) / (m (m - 3)) on the sample of the pair.
V_quartet is (1/N^2) sum_q v_q.  The quartets are grouped by distinct x when
a tree has at most F_MAX distinct values, and otherwise into F_MAX bins of
equal count, with Delta at the mean x of each bin.

The false-pass rate of each floor is the share of N_EVAL further shuffles of
the pair, independent of the shuffles of floor 1, whose quality exceeds the
floor.  For a shuffled pair, the shuffles of floor 1 have the same
distribution as for the pair itself, so floor 1 of the pair applies to them.
Floors 2 and 3 use the V and E0 of the pair.  For N_FLOOR_CHECK of the
shuffles, the script also computes floors 2 and 3 from the shuffled pair
itself, and records the spread of those values.

Data sets:
- NCLDV: the neighbor-joining anchor trees of the ten genes of the survey,
  45 pairs, on all 49 taxa and on random subsets of 35 and 25 taxa
  (REPLICATES subsets for each pair, seeded by the pair and the replicate).
- GTDB: neighbor-joining trees of six archaeal RNA polymerase markers, 15
  pairs, on one random subset of 100 and one of 200 of the taxa that all six
  share.

k is the scale constant of the full anchor trees of each data set.  Each
pair is compared on the sample of its shared taxa with N = QUARTET_N.  Cost
is wall time per pair on NUMBA_THREADS threads.
"""
import copy
import json
import math
import time
from statistics import NormalDist

import numba
import numpy as np

NUMBA_THREADS = 8
numba.set_num_threads(NUMBA_THREADS)
from runs import GTDB_RNAPOL, new_run
import evaluate as ev
from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices
from hifuku.metric import QuartetMetric
from hifuku.metric import quartet as qm
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable

DELTA = 0.01
R_SHUFFLES = 199
N_EVAL = 300
N_FLOOR_CHECK = 10
REPLICATES = 3
NCLDV_SIZES = (49, 35, 25)
GTDB_SIZES = (100, 200)
GTDB_MARKERS = ["TIGR02390", "TIGR03670", "TIGR02389", "TIGR00448", "PF03874", "PF01000"]
F_MAX = 512
Z_CANTELLI = math.sqrt((1.0 - DELTA) / DELTA)
Z_NORMAL = NormalDist().inv_cdf(1.0 - DELTA)

#: The pairs of positions that each topology code puts together.
PAIRS_OF_TYPE = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
POSITION_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def shuffled(tree, rng):
    out = copy.deepcopy(tree)
    g = out.global_leaf_indices.copy()
    g[:tree.n_leaves] = rng.permutation(g[:tree.n_leaves])
    out.global_leaf_indices = g
    return out


# -- the divergences of the two types, as in the quality-baseline derivation ----

def _entropy_bits(p):
    p = np.where(p > 0.0, p, 1.0)
    return -(p * np.log2(p)).sum(-1)


def _jsd(p, q):
    return np.maximum(_entropy_bits(0.5 * (p + q))
                      - 0.5 * (_entropy_bits(p) + _entropy_bits(q)), 0.0)


def _dist(x, t):
    other = np.exp(-x) / 3.0
    p = np.repeat(other[..., None], 3, -1)
    p[..., t] = 1.0 - 2.0 * other
    p[x == 0.0] = 1.0 / 3.0
    return p


def same_and_diff(u1, u2):
    a = _dist(np.repeat(u1[:, None], len(u2), 1), 0)
    b = np.repeat(u2[None, :], len(u1), 0)
    return _jsd(a, _dist(b, 0)), _jsd(a, _dist(b, 1))


# -- the variance V of the derivation ------------------------------------------

def _bins(x, resolved):
    """Bin index of each resolved quartet and the mean x of each bin."""
    xr = x[resolved]
    values = np.unique(xr)
    if len(values) <= F_MAX:
        index = np.searchsorted(values, xr)
        return index, values
    edges = np.quantile(xr, np.linspace(0.0, 1.0, F_MAX + 1)[1:-1])
    index = np.searchsorted(edges, xr, side="right")
    count = np.bincount(index, minlength=F_MAX)
    total = np.bincount(index, weights=xr, minlength=F_MAX)
    keep = count > 0
    remap = np.cumsum(keep) - 1
    return remap[index], total[keep] / count[keep]


def pair_histograms(pair_index, topology, x, n_pairs, scale):
    """H[pair, bin] = scale * sum of p_q(pair) over the quartets of the bin."""
    resolved = topology >= 0
    bins, reps = _bins(x, resolved)
    top = topology[resolved]
    pidx = pair_index[resolved]
    H = np.zeros((n_pairs, len(reps)))
    for k, (i, j) in enumerate(POSITION_PAIRS):
        together = np.zeros(len(top), dtype=bool)
        for code, pairs in enumerate(PAIRS_OF_TYPE):
            if (i, j) in pairs:
                together |= top == code
        p = together.astype(float) - 1.0 / 3.0
        np.add.at(H, (pidx[:, k], bins), scale * p)
    return H, reps


def variance(metric, t1, t2):
    """Return (V_pair, V_quartet, E0) of a pair on the metric's sample."""
    quartets = metric._sample_for(t1, t2)
    taxa = np.unique(quartets)
    m, n = len(taxa), quartets.shape[0]
    pos = np.searchsorted(taxa, quartets)
    n_pairs = m * (m - 1) // 2

    def unordered(a, b):
        return a * (2 * m - a - 1) // 2 + (b - a - 1)

    pair_index = np.stack([unordered(pos[:, i], pos[:, j]) for i, j in POSITION_PAIRS], 1)
    top1, c1, p1 = qm.quartet_columns(t1, quartets)
    top2, c2, p2 = qm.quartet_columns(t2, quartets)
    x1 = qm.scaled_lengths(c1, p1, metric.k)
    x2 = qm.scaled_lengths(c2, p2, metric.k)
    H1, r1 = pair_histograms(pair_index, top1, x1, n_pairs, 1.0 / n)
    H2, r2 = pair_histograms(pair_index, top2, x2, n_pairs,
                             math.comb(m, 2) / (6.0 * n))
    j_same, j_diff = same_and_diff(r1, r2)
    delta = j_diff - j_same
    M1 = 2.0 * H1.T @ H1          # the sum over ordered pairs a != b
    M2 = 2.0 * H2.T @ H2
    v_pair = 9.0 / 8.0 * float(np.trace(delta.T @ M1 @ delta @ M2)) / (m * (m - 3))

    u1, w1 = np.unique(x1, return_counts=True)
    u2, w2 = np.unique(x2, return_counts=True)
    js, jd = same_and_diff(u1, u2)
    prob2 = w2 / w2.sum()
    first = ((js + 2.0 * jd) / 3.0) @ prob2
    second = ((js ** 2 + 2.0 * jd ** 2) / 3.0) @ prob2
    v_quartet = float((w1 * (second - first ** 2)).sum()) / n ** 2
    e0 = float((w1 * first).sum()) / n
    return v_pair, v_quartet, e0


def derived_floors(metric, t1, t2):
    v_pair, v_quartet, e0 = variance(metric, t1, t2)
    sd = math.sqrt(v_pair + v_quartet)
    return {"cantelli": Z_CANTELLI * sd / e0, "normal": Z_NORMAL * sd / e0,
            "sd_quality": sd / e0, "v_pair": v_pair, "v_quartet": v_quartet}


# -- one pair --------------------------------------------------------------------

def measure_pair(metric, t1, t2, rng):
    out = {}
    terms = metric.terms(t1, t2)
    real = 1.0 - terms.shape / terms.baseline
    out["quality"] = real

    start = time.perf_counter()
    shuffle_terms = [metric.terms(t1, shuffled(t2, rng)) for _ in range(R_SHUFFLES)]
    q_fresh = np.array([1.0 - s.shape / s.baseline for s in shuffle_terms])
    floor1 = float(np.percentile(q_fresh, 100.0 * (1.0 - DELTA)))
    cost1 = time.perf_counter() - start
    q_reused = np.array([1.0 - s.shape / terms.baseline for s in shuffle_terms])
    floor1_reused = float(np.percentile(q_reused, 100.0 * (1.0 - DELTA)))

    start = time.perf_counter()
    floors = derived_floors(metric, t1, t2)
    cost23 = time.perf_counter() - start

    eval_terms, eval_pairs = [], []
    for _ in range(N_EVAL):
        t2s = shuffled(t2, rng)
        eval_terms.append(metric.terms(t1, t2s))
        if len(eval_pairs) < N_FLOOR_CHECK:
            eval_pairs.append(t2s)
    q_eval = np.array([1.0 - s.shape / s.baseline for s in eval_terms])
    q_eval_reused = np.array([1.0 - s.shape / terms.baseline for s in eval_terms])
    own = [derived_floors(metric, t1, t2s) for t2s in eval_pairs]

    out["shuffle"] = {
        "floor": floor1, "false_pass": float(np.mean(q_eval > floor1)),
        "passes": bool(real > floor1), "cost_s": cost1,
        "floor_reused_E0": floor1_reused,
        "false_pass_reused_E0": float(np.mean(q_eval_reused > floor1_reused)),
        "max_abs_quality_change_reused_E0": float(np.max(np.abs(q_fresh - q_reused))),
    }
    for name in ("cantelli", "normal"):
        values = np.array([f[name] for f in own])
        out[name] = {
            "floor": floors[name], "false_pass": float(np.mean(q_eval > floors[name])),
            "passes": bool(real > floors[name]), "cost_s": cost23,
            "own_floor_relative_sd": float(values.std(ddof=1) / values.mean()),
        }
    out["model_sd_quality"] = floors["sd_quality"]
    out["v_pair"], out["v_quartet"] = floors["v_pair"], floors["v_quartet"]
    out["null_sd_quality"] = float(q_eval.std(ddof=1))
    out["null_mean_quality"] = float(q_eval.mean())
    return out


# -- the data sets ---------------------------------------------------------------

def run_set(name, trees, labels, sizes, replicates, seed):
    metric = QuartetMetric.from_anchors(trees)
    taxa = ev.common_taxa(trees)
    rows = []
    for size in sizes:
        reps = 1 if size >= len(taxa) else replicates
        for rep in range(reps):
            for i in range(len(trees)):
                for j in range(i + 1, len(trees)):
                    rng = np.random.default_rng([seed, size, rep, i, j])
                    if size >= len(taxa):
                        a, b = trees[i], trees[j]
                    else:
                        keep = set(int(t) for t in rng.choice(taxa, size=size, replace=False))
                        a, b = ev.prune(trees[i], keep), ev.prune(trees[j], keep)
                    row = measure_pair(metric, a, b, rng)
                    row.update({"set": name, "taxa": size, "replicate": rep,
                                "genes": [labels[i], labels[j]]})
                    rows.append(row)
                    print(f"{name} m={size} r{rep} {labels[i]}-{labels[j]} "
                          f"q {row['quality']:.3f} null sd {row['null_sd_quality']:.4f} "
                          f"model sd {row['model_sd_quality']:.4f} "
                          f"floors {row['shuffle']['floor']:.3f} "
                          f"{row['cantelli']['floor']:.3f} {row['normal']['floor']:.3f}",
                          flush=True)
    return metric.k, rows


def ncldv_trees():
    survey, _ = ev.load_cloud()
    labels = [a.label for a in survey.alignments]
    return [survey.alignment(label).nj_tree for label in labels], labels


def gtdb_trees():
    table = TaxonTable()
    trees = [nj_tree(load_alignment(f"{GTDB_RNAPOL}/{g}.faa", table), table,
                     label=g, min_occupancy=0.0) for g in GTDB_MARKERS]
    for t in trees:
        _set_global_leaf_indices(t, table)
    common = set(int(v) for v in ev.common_taxa(trees))
    return [ev.prune(t, common) for t in trees], list(GTDB_MARKERS)


out = {"delta": DELTA, "r_shuffles": R_SHUFFLES, "n_eval": N_EVAL,
       "n_floor_check": N_FLOOR_CHECK, "f_max": F_MAX, "threads": NUMBA_THREADS,
       "z_cantelli": Z_CANTELLI, "z_normal": Z_NORMAL, "sets": {}}
trees, labels = ncldv_trees()
k, rows = run_set("NCLDV", trees, labels, NCLDV_SIZES, REPLICATES, 1)
out["sets"]["NCLDV"] = {"k": k, "pairs": rows}
start = time.perf_counter()
trees, labels = gtdb_trees()
out["gtdb_tree_build_s"] = time.perf_counter() - start
out["gtdb_common_taxa"] = int(trees[0].n_leaves)
k, rows = run_set("GTDB", trees, labels, GTDB_SIZES, 1, 2)
out["sets"]["GTDB"] = {"k": k, "pairs": rows}

table = []
for set_name, data in out["sets"].items():
    sizes = sorted({r["taxa"] for r in data["pairs"]}, reverse=True)
    for size in sizes:
        rs = [r for r in data["pairs"] if r["taxa"] == size]
        for floor in ("shuffle", "cantelli", "normal"):
            table.append({
                "set": set_name, "taxa": size, "floor": floor, "pairs": len(rs),
                "median_floor": float(np.median([r[floor]["floor"] for r in rs])),
                "false_pass": float(np.mean([r[floor]["false_pass"] for r in rs])),
                "real_passing": int(sum(r[floor]["passes"] for r in rs)),
                "median_cost_s": float(np.median([r[floor]["cost_s"] for r in rs])),
            })
out["table"] = table

RUN = new_run("quality_floors")
json.dump(out, open(RUN / "results.json", "w"), indent=1)
print(f"{'set':6s} {'m':>4s} {'floor':9s} {'median':>7s} {'false':>7s} {'pass':>7s} {'cost s':>8s}")
for t in table:
    print(f"{t['set']:6s} {t['taxa']:4d} {t['floor']:9s} {t['median_floor']:7.3f} "
          f"{t['false_pass']:7.4f} {t['real_passing']:3d}/{t['pairs']:<3d} {t['median_cost_s']:8.3f}")
print(RUN)
