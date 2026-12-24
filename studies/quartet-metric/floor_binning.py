"""The change of the quality floor from the grouping of scaled lengths.

The Cantelli floor of hifuku.metric.quartet.quality_floor computes V_pair
over groups of scaled lengths.  A tree with more than QUARTET_FLOOR_BINS
distinct lengths among its resolved quartets is put into that many groups of
equal count.  This script compares, on the pairs of quality_floors.py:

- the floor at QUARTET_FLOOR_BINS groups;
- the floor with one group for each distinct length (exact), when both
  trees have at most EXACT_LIMIT distinct lengths;
- the floor at FINE_BINS groups, for the pairs where the exact floor is too
  large to compute;
- the floor of the stored run of quality_floors.py, which computed V with
  its own code before that code moved into the library.

It records the relative change of the floor and the wall time of each form,
on NUMBA_THREADS threads.
"""
import json
import math
import time

import numba
import numpy as np

NUMBA_THREADS = 8
numba.set_num_threads(NUMBA_THREADS)
from runs import GTDB_RNAPOL, HERE, new_run
import evaluate as ev
from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices
from hifuku.constants import QUARTET_FLOOR_BINS, QUARTET_QUALITY_DELTA
from hifuku.metric import QuartetMetric
from hifuku.metric import quartet as qm
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable

STORED = HERE / "results_quality_floors" / "20261223T151143Z" / "results.json"
EXACT_LIMIT = 4096
FINE_BINS = 4096
REPLICATES = 3
NCLDV_SIZES = (49, 35, 25)
GTDB_SIZES = (100, 200)
GTDB_MARKERS = ["TIGR02390", "TIGR03670", "TIGR02389", "TIGR00448", "PF03874", "PF01000"]


def columns(metric, t1, t2):
    quartets, m = metric._sample_and_taxa(t1, t2)
    top1, c1, p1 = qm.quartet_columns(t1, quartets)
    top2, c2, p2 = qm.quartet_columns(t2, quartets)
    x1 = qm.scaled_lengths(c1, p1, metric.k)
    x2 = qm.scaled_lengths(c2, p2, metric.k)
    return quartets, m, top1, x1, top2, x2


def timed_floor(cols, e0, bins):
    start = time.perf_counter()
    value = qm.quality_floor(*cols, e0, QUARTET_QUALITY_DELTA, bins)
    return value, time.perf_counter() - start


def run_set(name, trees, labels, sizes, replicates, seed, stored):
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
                    cols = columns(metric, a, b)
                    e0 = qm.unrelated_baseline(cols[3], cols[5])
                    distinct = max(int(np.unique(cols[3][cols[2] >= 0]).shape[0]),
                                   int(np.unique(cols[5][cols[4] >= 0]).shape[0]))
                    binned, t_binned = timed_floor(cols, e0, QUARTET_FLOOR_BINS)
                    row = {"set": name, "taxa": size, "replicate": rep,
                           "genes": [labels[i], labels[j]], "distinct": distinct,
                           "binned": binned, "binned_s": t_binned}
                    if distinct <= EXACT_LIMIT:
                        row["reference"], row["reference_s"] = timed_floor(cols, e0, 10 ** 9)
                        row["reference_kind"] = "exact"
                    else:
                        row["reference"], row["reference_s"] = timed_floor(cols, e0, FINE_BINS)
                        row["reference_kind"] = f"{FINE_BINS} bins"
                    row["relative_change"] = (binned - row["reference"]) / row["reference"]
                    old = stored.get((name, size, rep, labels[i], labels[j]))
                    row["stored_cantelli"] = old
                    row["relative_to_stored"] = (binned - old) / old
                    rows.append(row)
                    print(f"{name} m={size} r{rep} {labels[i]}-{labels[j]} distinct {distinct} "
                          f"binned {binned:.5f} ({t_binned:.3f}s) {row['reference_kind']} "
                          f"{row['reference']:.5f} ({row['reference_s']:.3f}s) "
                          f"stored {old:.5f}", flush=True)
    return rows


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


old = json.load(open(STORED))
stored = {(r["set"], r["taxa"], r["replicate"], *r["genes"]): r["cantelli"]["floor"]
          for data in old["sets"].values() for r in data["pairs"]}
rows = run_set("NCLDV", *ncldv_trees(), NCLDV_SIZES, REPLICATES, 1, stored)
rows += run_set("GTDB", *gtdb_trees(), GTDB_SIZES, 1, 2, stored)

summary = []
for name in ("NCLDV", "GTDB"):
    for size in sorted({r["taxa"] for r in rows if r["set"] == name}, reverse=True):
        rs = [r for r in rows if r["set"] == name and r["taxa"] == size]
        change = np.abs([r["relative_change"] for r in rs])
        stored_change = np.abs([r["relative_to_stored"] for r in rs])
        summary.append({
            "set": name, "taxa": size, "pairs": len(rs),
            "reference": sorted({r["reference_kind"] for r in rs}),
            "distinct_median": float(np.median([r["distinct"] for r in rs])),
            "abs_relative_change_median": float(np.median(change)),
            "abs_relative_change_max": float(change.max()),
            "abs_relative_to_stored_max": float(stored_change.max()),
            "binned_s_median": float(np.median([r["binned_s"] for r in rs])),
            "reference_s_median": float(np.median([r["reference_s"] for r in rs])),
        })

RUN = new_run("floor_binning")
json.dump({"bins": QUARTET_FLOOR_BINS, "exact_limit": EXACT_LIMIT, "fine_bins": FINE_BINS,
           "threads": NUMBA_THREADS, "stored_run": str(STORED.relative_to(HERE)),
           "pairs": rows, "summary": summary}, open(RUN / "results.json", "w"), indent=1)
for s in summary:
    print(s)
print(RUN)
