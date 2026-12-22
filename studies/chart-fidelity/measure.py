#!/usr/bin/env python
"""Measure how faithfully a survey's charts show the trees of its archives.

For every survey record of one survey file, this script compares the elites'
positions on the chart with their exact tree distances, which are the chart's
own metric computed for every pair.  It writes six tables, as CSV files, into
an output folder:

- ``fidelity.csv``: trustworthiness and continuity, the squared correlation of
  the distances, the fraction of squared distance kept, and the minimum
  spanning tree extension factor, for the chart and for the best plane.  The
  best plane is two-dimensional classical scaling of the exact distances.  The
  table also gives the median and the 90th percentile of the out-of-plane
  residual, the median tree distance and the intrinsic dimension.
- ``niches.csv``: the tree distance between elites that lie within a
  separation on the chart, against all pairs, for separations of one cell
  side and of a half, a quarter and an eighth of it (``SEPARATIONS``).  For
  those pairs it also gives the median Robinson-Foulds count, the share of
  pairs with one topology, and the median share of the squared distance that
  the length term holds.  It also gives the distance that the topology term
  alone gives at the median count, and the distance of one interchange over
  the median distance of all pairs.
- ``clusters.csv``: the best silhouette coefficient of average-linkage
  clustering, from two to eight clusters, from the exact distances and from
  the chart, and the adjusted mutual information of the two clusterings.
- ``metric_terms.csv``: the length term and the topology term of the metric,
  over a subsample of elite pairs and of elite-to-anchor pairs.
- ``anchor_terms.csv``: the two terms for each pair of anchors of each chart.
- ``dimensions.csv``: the product of trustworthiness and continuity of
  classical scaling in one to eight dimensions, and the first dimension at
  which both pass 0.95.
- ``terminal_share.csv``: the share of each tree's squared split-length vector
  that its terminal splits hold, over the elites and for the anchors.

Ref: smith2022robust (trustworthiness and continuity; the minimum spanning
tree extension factor; silhouette inflation; the dimension count).
Ref: kuhner1994branch (the split-length vector; terminal splits included).

    python measure.py SURVEY.h5 OUT_DIR
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score

from hifuku.metric.branch_score import _shared_parts
from hifuku.ordination import (distances, faithfulness, intrinsic_dimension, mds,
                               split_coordinates)
from hifuku.survey_io import Survey

#: The largest number of clusters the silhouette search tries.
MAX_CLUSTERS = 8
#: Trustworthiness and continuity use this many nearest neighbors, or fewer on
#: a small archive.
NEIGHBORS = 10
#: The elites read for the metric terms.  The terms are computed pair by pair
#: in Python, so the elites are subsampled evenly to about this many.
TERM_SAMPLE = 60
#: The dimensions of classical scaling that the dimension count tries.
DIMENSIONS = (1, 2, 3, 4, 5, 6, 8)
#: The separations on the chart, as fractions of the cell side, at which the
#: tree distance between elites is read.
SEPARATIONS = (1.0, 0.5, 0.25, 0.125)
#: The threshold that trustworthiness and continuity must both pass.
FIDELITY_PASS = 0.95


def mst_extension(D, X):
    """The length on the map of the minimum spanning tree of ``D``, over the
    length of the minimum spanning tree of the map's own distances."""
    M = squareform(pdist(X))
    T = minimum_spanning_tree(D).tocoo()
    return M[T.row, T.col].sum() / minimum_spanning_tree(M).sum()


def best_clustering(D):
    """``(silhouette, k, labels)`` of the average-linkage clustering of ``D``
    with the best silhouette, over two to MAX_CLUSTERS clusters."""
    Z = linkage(squareform(D, checks=False), "average")
    best = (-1.0, 1, None)
    for k in range(2, MAX_CLUSTERS + 1):
        labels = fcluster(Z, k, "maxclust")
        if len(set(labels)) < 2:
            continue
        s = silhouette_score(D, labels, metric="precomputed")
        if s > best[0]:
            best = (s, k, labels)
    return best


def map_scores(D, X, k):
    """Fidelity of the embedding ``X`` against the distances ``D``."""
    f = faithfulness(D, X, k=k)
    M = squareform(pdist(X))
    iu = np.triu_indices(D.shape[0], 1)
    r = np.corrcoef(D[iu], M[iu])[0, 1]
    return dict(trustworthiness=f.trustworthiness, continuity=f.continuity,
                t_times_c=f.trustworthiness * f.continuity, r2=r * r,
                squared_distance_kept=(M[iu] ** 2).sum() / (D[iu] ** 2).sum(),
                mst_extension=mst_extension(D, X))


def terms(t1, t2):
    """``(length term, topology term)`` of the metric for two trees, or None
    when the two share too few taxa."""
    parts = _shared_parts(t1, t2, None)
    if parts is None:
        return None
    A, B, C, rf, m = parts
    if A <= 0 or C <= 0:
        return None
    rf_max = 2.0 * m - 6.0
    return 1.0 - B / math.sqrt(A * C), (rf / rf_max if rf_max > 0 else 0.0)


def terminal_share(tree):
    """The share of the squared split-length vector held by terminal splits."""
    keys, lengths = tree.split_arrays()
    full = tree.full_value()
    leaves = [v for v in range(tree.n_nodes) if tree.left_child[v] < 0]
    terminal = {tree.split_key(v, full) for v in leaves}
    squares = lengths * lengths
    held = np.fromiter((int(k) in terminal for k in keys), dtype=bool,
                       count=keys.size)
    return math.fsum(squares[held].tolist()) / math.fsum(squares.tolist())


def summary(prefix, values):
    """The median and the extremes of one term, named with ``prefix``."""
    v = np.asarray(values)
    return {f"{prefix}_median": np.median(v), f"{prefix}_min": v.min(),
            f"{prefix}_max": v.max()}


def measure(path: Path, out: Path) -> None:
    survey = Survey.load(path, verify=False)
    metric = survey.metric
    rows = {name: [] for name in ("fidelity", "niches", "clusters", "metric_terms",
                                  "anchor_terms", "dimensions", "terminal_share")}

    for index, chart in enumerate(survey.charts):
        tri = chart.triangle
        anchors = [tri.r1, tri.r2, tri.r3]
        for i in range(3):
            for j in range(i + 1, 3):
                t = terms(anchors[i], anchors[j])
                if t:
                    rows["anchor_terms"].append(dict(
                        chart=index, anchor_a=chart.anchors[i],
                        anchor_b=chart.anchors[j], length=t[0], topology=t[1]))
        for label, tree in zip(chart.anchors, anchors):
            rows["terminal_share"].append(dict(
                chart=index, gene=label, trees="anchor", n=1,
                median=terminal_share(tree), p10=None, p90=None))

    for _run, rec in survey.records():
        arch = rec.archive
        keys = list(arch.elites)
        trees = [arch.tree_at(key) for key in keys]
        n = len(trees)
        k = min(NEIGHBORS, (n - 1) // 2)
        iu = np.triu_indices(n, 1)
        head = dict(gene=rec.gene, chart=rec.chart, n=n)
        print(f"{rec.gene}: {n} elites", flush=True)

        D = distances(trees, metric)
        x, y, _logL, z = arch.points(coords="cartesian")
        X = np.column_stack([x, y])
        chart_scores = map_scores(D, X, k)
        plane_scores = map_scores(D, mds(D, 2), k)
        rows["fidelity"].append({
            **head,
            **{f"chart_{key}": v for key, v in chart_scores.items()},
            **{f"plane_{key}": v for key, v in plane_scores.items()},
            "z_median": np.median(z), "z_p90": np.quantile(z, 0.9),
            "distance_median": np.median(D[iu]),
            "intrinsic_dimension": intrinsic_dimension(D)})

        # Chart distance in barycentric units, the units of the cell side.
        # The Robinson-Foulds count and the length term of each pair, from the
        # two blocks of the split coordinates.
        V = split_coordinates(trees, metric)
        width = V.shape[1] // 2
        lengths, marks = V[:, :width], V[:, width:]
        mark = marks[marks > 0].min()
        lam1, lam2, _logL, _z = arch.points(coords="barycentric")
        B = squareform(pdist(np.column_stack([lam1, lam2])))
        for separation in SEPARATIONS:
            within = B[iu] <= separation * arch.cell
            near = D[iu][within]
            if near.size:
                a, b = iu[0][within], iu[1][within]
                rf = np.rint(((marks[a] - marks[b]) ** 2).sum(axis=1) / mark**2)
                length_term = ((lengths[a] - lengths[b]) ** 2).sum(axis=1)
                rows["niches"].append(dict(
                    **head, cell=arch.cell, separation=separation,
                    pairs_within_cell=near.size,
                    near_median=np.median(near), near_p90=np.quantile(near, 0.9),
                    near_max=near.max(), all_median=np.median(D[iu]),
                    median_ratio=np.median(near) / np.median(D[iu]),
                    rf_median=np.median(rf), same_topology=np.mean(rf == 0),
                    length_share_median=np.median(length_term / near**2),
                    # The topology term alone, sqrt(w RF / (2 m - 6)); one
                    # marked split squares to w / (2 m - 6).
                    topology_distance=mark * np.sqrt(np.median(rf)),
                    interchange_ratio=mark * np.sqrt(2.0) / np.median(D[iu])))

        s_exact, k_exact, lab_exact = best_clustering(D)
        s_chart, k_chart, lab_chart = best_clustering(squareform(pdist(X)))
        rows["clusters"].append(dict(
            **head, silhouette_exact=s_exact, clusters_exact=k_exact,
            silhouette_chart=s_chart, clusters_chart=k_chart,
            inflation=s_chart - s_exact,
            agreement=(adjusted_mutual_info_score(lab_exact, lab_chart)
                       if lab_exact is not None and lab_chart is not None
                       else None)))

        sample = trees[::max(1, n // TERM_SAMPLE)]
        pair = [t for a in range(len(sample)) for b in range(a + 1, len(sample))
                if (t := terms(sample[a], sample[b]))]
        tri = survey.charts[rec.chart].triangle
        to_anchor = [t for tree in sample for a in (tri.r1, tri.r2, tri.r3)
                     if (t := terms(tree, a))]
        pl_, pt = zip(*pair)
        al, at = zip(*to_anchor)
        rows["metric_terms"].append(dict(
            **head, sample=len(sample),
            **summary("pair_length", pl_), **summary("pair_topology", pt),
            pair_topology_above_095=float(np.mean(np.asarray(pt) > 0.95)),
            **summary("anchor_length", al), **summary("anchor_topology", at),
            anchor_topology_above_095=float(np.mean(np.asarray(at) > 0.95)),
            anchor_length_sd=float(np.std(al)),
            anchor_topology_sd=float(np.std(at))))

        dims = {"chart_t_times_c": chart_scores["t_times_c"]}
        first = None
        for d in DIMENSIONS:
            f = faithfulness(D, mds(D, d), k=k)
            dims[f"dim_{d}"] = f.trustworthiness * f.continuity
            if (first is None and f.trustworthiness > FIDELITY_PASS
                    and f.continuity > FIDELITY_PASS):
                first = d
        rows["dimensions"].append(dict(**head, **dims, first_passing=first))

        shares = np.array([terminal_share(t) for t in trees])
        rows["terminal_share"].append(dict(
            chart=rec.chart, gene=rec.gene, trees="elites", n=n,
            median=np.median(shares), p10=np.quantile(shares, 0.1),
            p90=np.quantile(shares, 0.9)))

    out.mkdir(parents=True, exist_ok=True)
    for name, table in rows.items():
        frame = pl.DataFrame(table, infer_schema_length=None)
        frame.write_csv(out / f"{name}.csv")
        with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3,
                       tbl_width_chars=400):
            print(f"\n{name}\n{frame}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__.rsplit("\n\n", 1)[-1].strip())
    measure(Path(sys.argv[1]), Path(sys.argv[2]))
