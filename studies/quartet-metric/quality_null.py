"""The quality of the quartet metric for unrelated trees: a label-permuted null.

The quality of a pair is 1 - d_shape^2 / E0, with E0 the plug-in baseline
of docs/theory/algebra/
endres2003metric-lin1991divergence-quartet-quality-baseline.py.  For two
trees of unrelated topology the quality is near 0.  A floor of the quality
must be above the spread of that value.

The script compares the neighbor-joining anchor trees of the ten genes of the
survey, 45 pairs on 49 shared taxa, with the metric of the framework (k from
the anchor trees).  For each pair it records:

- the quality of the pair;
- the quality of the pair after a uniform random permutation of the taxon
  labels of the second tree, for PERMUTATIONS permutations: mean, standard
  deviation, and the 99th percentile and the maximum;
- the standard deviation of d_shape^2 under the independent-quartet model,
  in which each sampled quartet of the first tree meets an independent
  uniform quartet of the sample in the second tree, with a uniform type.
  Under that model the mean of d_shape^2 is E0 exactly, and its variance is
  (1/N^2) sum_q v_q, with v_q the variance of the divergence of quartet q.
  This is the spread from the sample alone;
- the standard deviation of the pair term in the limit of long central
  lengths: -(18 / (m (m - 1))) sum_{a<b} beta_1(a, b) beta_2(s(a), s(b)),
  with beta(a, b) = alpha(a, b) - 1/3 and alpha(a, b) the share of the
  quartets that hold a and b in which the tree pairs a with b, over every
  quartet of the taxa.  The script measures its spread over random
  permutations s.  This is the spread from the dependence of quartets that
  share two taxa.

For five pairs it also repeats the permuted null at several sample sizes N,
up to every quartet of the taxa, to show how the spread changes with N.
"""
import copy
import itertools
import json
import math

import numba
import numpy as np

numba.set_num_threads(8)
from runs import new_run
import evaluate as ev
from hifuku.metric import QuartetMetric
from hifuku.metric import quartet as qm

PERMUTATIONS = 100
N_VALUES = (1024, 4096, 16384, 65536, None)   # None: every quartet
N_PAIRS = ((0, 1), (2, 6), (4, 9), (5, 6), (0, 5))

survey, _ = ev.load_cloud()
labels = [a.label for a in survey.alignments]
trees = [survey.alignment(label).nj_tree for label in labels]
taxa = np.sort(trees[0].global_leaf_indices[:trees[0].n_leaves])
m = len(taxa)
assert all(set(t.global_leaf_indices[:t.n_leaves].tolist()) == set(taxa.tolist())
           for t in trees)
metric = QuartetMetric.from_anchors(trees)
rng = np.random.default_rng(0)


def permuted(tree):
    out = copy.deepcopy(tree)
    g = out.global_leaf_indices.copy()
    g[:tree.n_leaves] = rng.permutation(g[:tree.n_leaves])
    out.global_leaf_indices = g
    return out


def quality(terms):
    return 1.0 - terms.shape / terms.baseline


def null_qualities(metric, i, j):
    return np.array([quality(metric.terms(trees[i], permuted(trees[j])))
                     for _ in range(PERMUTATIONS)])


def summary(q):
    return {"mean": float(q.mean()), "sd": float(q.std(ddof=1)),
            "q99": float(np.percentile(q, 99)), "max": float(q.max())}


# -- the independent-quartet model ---------------------------------------------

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


def independent_model_sd(metric, t1, t2):
    """sqrt((1/N^2) sum_q v_q) and E0 for one pair, on the metric's sample."""
    quartets = metric._sample_for(t1, t2)
    _, c1, p1 = qm.quartet_columns(t1, quartets)
    _, c2, p2 = qm.quartet_columns(t2, quartets)
    u1, w1 = np.unique(qm.scaled_lengths(c1, p1, metric.k), return_counts=True)
    u2, w2 = np.unique(qm.scaled_lengths(c2, p2, metric.k), return_counts=True)
    a = _dist(np.repeat(u1[:, None], len(u2), 1), 0)
    j_same = _jsd(a, _dist(np.repeat(u2[None, :], len(u1), 0), 0))
    j_diff = _jsd(a, _dist(np.repeat(u2[None, :], len(u1), 0), 1))
    p2w = w2 / w2.sum()
    first = ((j_same + 2.0 * j_diff) / 3.0) @ p2w
    second = ((j_same ** 2 + 2.0 * j_diff ** 2) / 3.0) @ p2w
    n = int(w1.sum())
    variance = float((w1 * (second - first ** 2)).sum()) / n ** 2
    return math.sqrt(variance), float((w1 * first).sum()) / n


# -- the pair term in the limit of long central lengths -------------------------

ALL_QUARTETS = np.array(list(itertools.combinations(taxa.tolist(), 4)), dtype=np.int64)
_POS = {int(v): k for k, v in enumerate(taxa)}
_IDX = np.vectorize(_POS.get)(ALL_QUARTETS)
_PAIRS_OF_TYPE = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def beta(tree):
    """alpha(a, b) - 1/3 over every quartet of the taxa, zero diagonal."""
    topology, _, _ = qm.quartet_columns(tree, ALL_QUARTETS)
    count = np.zeros((m, m))
    for code, pairs in enumerate(_PAIRS_OF_TYPE):
        sel = topology == code
        for a, b in pairs:
            np.add.at(count, (_IDX[sel, a], _IDX[sel, b]), 1.0)
    alpha = (count + count.T) / math.comb(m - 2, 2)
    out = alpha - 1.0 / 3.0
    np.fill_diagonal(out, 0.0)
    return out


BETA = [beta(t) for t in trees]


def pair_term_sd(i, j, draws=2000):
    b1, b2 = BETA[i], BETA[j]
    values = np.empty(draws)
    for r in range(draws):
        s = rng.permutation(m)
        values[r] = 0.5 * (b1 * b2[np.ix_(s, s)]).sum()
    return 18.0 / (m * (m - 1)) * float(values.std(ddof=1))


# -- the runs --------------------------------------------------------------------

out = {"m": m, "k": metric.k, "N": metric.n, "permutations": PERMUTATIONS,
       "genes": labels, "pairs": []}
for i in range(len(trees)):
    for j in range(i + 1, len(trees)):
        terms = metric.terms(trees[i], trees[j])
        q_null = null_qualities(metric, i, j)
        sd_model, e0_model = independent_model_sd(metric, trees[i], trees[j])
        out["pairs"].append({
            "genes": [labels[i], labels[j]],
            "E0": terms.baseline, "d_shape2": terms.shape,
            "quality": quality(terms),
            "null_quality": summary(q_null),
            "independent_model_sd_d2": sd_model,
            "independent_model_sd_quality": sd_model / e0_model,
            "pair_term_sd_d2_long_lengths": pair_term_sd(i, j),
            "pair_term_sd_quality_long_lengths": pair_term_sd(i, j) / terms.baseline,
        })
        print(f"{labels[i]:>15s} {labels[j]:>15s} q {quality(terms):.3f}  "
              f"null sd {q_null.std(ddof=1):.4f} max {q_null.max():.4f}  "
              f"model sd {sd_model / e0_model:.4f}")

by_n = {}
for n in N_VALUES:
    met = QuartetMetric(k=metric.k, n=n if n is not None else math.comb(m, 4))
    rows = []
    for i, j in N_PAIRS:
        q_null = null_qualities(met, i, j)
        sd_model, e0_model = independent_model_sd(met, trees[i], trees[j])
        rows.append({"genes": [labels[i], labels[j]], "null_quality": summary(q_null),
                     "independent_model_sd_quality": sd_model / e0_model})
    by_n[str(n if n is not None else math.comb(m, 4))] = rows
    print(f"N {met.n:7d}  null sd " + " ".join(f"{r['null_quality']['sd']:.4f}" for r in rows)
          + "   model sd " + " ".join(f"{r['independent_model_sd_quality']:.4f}" for r in rows))
out["by_n"] = by_n

real = np.array([p["quality"] for p in out["pairs"]])
null_sd = np.array([p["null_quality"]["sd"] for p in out["pairs"]])
model_sd = np.array([p["independent_model_sd_quality"] for p in out["pairs"]])
pair_sd = np.array([p["pair_term_sd_quality_long_lengths"] for p in out["pairs"]])
out["summary"] = {
    "real_quality_min_median_max": [float(real.min()), float(np.median(real)), float(real.max())],
    "null_sd_min_median_max": [float(null_sd.min()), float(np.median(null_sd)), float(null_sd.max())],
    "null_max_over_all": float(max(p["null_quality"]["max"] for p in out["pairs"])),
    "model_sd_min_median_max": [float(model_sd.min()), float(np.median(model_sd)), float(model_sd.max())],
    "pair_term_sd_min_median_max": [float(pair_sd.min()), float(np.median(pair_sd)), float(pair_sd.max())],
}

RUN = new_run("quality_null")
json.dump(out, open(RUN / "results.json", "w"), indent=1)
print(json.dumps(out["summary"], indent=1))
print(RUN)
