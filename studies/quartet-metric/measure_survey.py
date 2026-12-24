#!/usr/bin/env python
"""Measure the chart fidelity and the ordination quality of one survey file.

The script works for a survey with the branch-score metric and for a survey
with the quartet metric.  For each survey record, it gets the exact tree
distance of every pair of elites with the metric of the survey.  For the
quartet metric, all the elites of a record are compared on one quartet
sample of ``QUARTET_N`` quartets, from the taxa that they all hold
(``hifuku.ordination.cloud_sample``).  The position in the plane of each
elite of a quartet survey comes from the anchor distances on the placement
taxa of its gene, on the sample of N_g quartets that placed the gene
(``Framework.anchors_on_placement_taxa``), as in
``hifuku.fidelity.measure_record``.  The script then writes these tables,
as CSV files, into an output folder:

- ``records.csv``: for each record, the chart and its anchors, the number of
  elites, the cell side of the archive, the size N_g of the quartet sample
  that placed the gene (0 for the branch score), and the size of the sample
  of the exact distances.
- ``fidelity.csv``: the chart fidelity of ``hifuku.fidelity`` (the record
  measure: trustworthiness and continuity with their standard errors, the
  fraction of squared distance kept, the out-of-plane residual, and the tree
  distance within one cell side over the median), and the measures of the
  study chart-fidelity from the full distance matrix: trustworthiness,
  continuity, their product, the squared correlation of the distances, the
  fraction of squared distance kept and the minimum spanning tree extension
  factor, for the chart and for the best plane (two-dimensional classical
  scaling of the exact distances), and the intrinsic dimension.
- ``dimensions.csv``: the product of trustworthiness and continuity of
  classical scaling in one to eight dimensions, and the first dimension at
  which both pass 0.95.
- ``clusters.csv``: the best silhouette coefficient of average-linkage
  clustering, from two to eight clusters, from the exact distances and from
  the chart, and the adjusted mutual information of the two clusterings.
- ``matched.csv``: only with ``--match``.  For each gene with more elites
  than the gene has in the survey file given, trustworthiness and
  continuity of the chart and of the best plane on an evenly spaced subset
  of the elites, of the size in that file.  The neighborhood measures
  depend on the number of points, so this subset compares the two surveys
  at one size.  The subset is evenly spaced in the key order of the
  archive, and is not random.

Every table has the result digest of each record, so that a table can be
checked against the records it was measured from.

With ``--metric-from OTHER.h5``, the distances come from the metric of that
survey file in place of the survey's own, for example quartet distances of
the elites of a branch-score survey.  The chart was made with the other
metric, so the script then writes only the measures of the elites' own
distances: ``records.csv``, the best plane and the intrinsic dimension in
``fidelity.csv``, ``dimensions.csv``, and the silhouette from the exact
distances in ``clusters.csv``.

With ``--matched-only``, the script writes only ``matched.csv``, and
computes the distances of each subset only.

The measures of a mapping are those of the study chart-fidelity
(``studies/chart-fidelity/measure.py``), with its constants.

Ref: smith2022robust (trustworthiness and continuity; the minimum spanning
tree extension factor; silhouette inflation; the dimension count).
Ref: venna2001neighborhood (trustworthiness and continuity).

    python measure_survey.py SURVEY.h5 OUT_DIR [--match OTHER.h5]
        [--metric-from OTHER.h5] [--matched-only]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score

from hifuku.fidelity import distance_fidelity, measure_record
from hifuku.metric import QuartetMetric
from hifuku.ordination import (cloud_sample, distances, faithfulness,
                               intrinsic_dimension, mds, quartet_distances)
from hifuku.survey_io import Survey

#: The largest number of clusters the silhouette search tries.
MAX_CLUSTERS = 8
#: Trustworthiness and continuity use this many nearest neighbors, or fewer on
#: a small archive.
NEIGHBORS = 10
#: The dimensions of classical scaling that the dimension count tries.
DIMENSIONS = (1, 2, 3, 4, 5, 6, 8)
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


def exact_distances(trees, metric):
    """The distance matrix of every pair of trees, and the size of the sample
    it was computed on (0 for the branch score)."""
    if isinstance(metric, QuartetMetric):
        n = len(trees)
        found = quartet_distances(trees, metric, max_pairs=max(1, n * (n - 1) // 2))
        return found.D, len(found.sample)
    return distances(trees, metric), 0


def elite_counts(path: Path) -> dict:
    """The number of elites of each gene in a survey file."""
    survey = Survey.load(path, verify=False)
    return {rec.gene: len(rec.archive.elites) for _run, rec in survey.records()}


def even_subset(n: int, size: int) -> np.ndarray:
    """``size`` positions evenly spaced in ``0 .. n - 1``, in the key order of
    the archive.  The subset is not random."""
    return np.unique(np.round(np.linspace(0, n - 1, size)).astype(np.int64))


def matched_row(head, subset, Ds, Xs):
    """Trustworthiness and continuity of the chart and of the best plane on a
    subset of elites, from the distances ``Ds`` of the subset."""
    ks = min(NEIGHBORS, (subset.size - 1) // 2)
    fc = faithfulness(Ds, Xs, k=ks)
    fp = faithfulness(Ds, mds(Ds, 2), k=ks)
    return dict(**head, subset=int(subset.size),
                chart_trustworthiness=fc.trustworthiness,
                chart_continuity=fc.continuity,
                plane_trustworthiness=fp.trustworthiness,
                plane_continuity=fp.continuity)


def measure(path: Path, out: Path, match: Path | None,
            metric_from: Path | None = None, matched_only: bool = False) -> None:
    survey = Survey.load(path, verify=False)
    cross = metric_from is not None
    metric = Survey.load(metric_from, verify=False).metric if cross else survey.metric
    targets = elite_counts(match) if match is not None else {}
    rows = {name: [] for name in ("records", "fidelity", "dimensions", "clusters",
                                  "matched")}

    for _run, rec in survey.records():
        started = time.time()
        arch = rec.archive
        keys = list(arch.elites)
        trees = [arch.tree_at(key) for key in keys]
        n = len(trees)
        k = min(NEIGHBORS, (n - 1) // 2)
        head = dict(gene=rec.gene, chart=rec.chart, n=n,
                    result_digest=rec.result_digest)
        print(f"{rec.gene}: {n} elites", flush=True)
        # A quartet survey placed each elite with the anchor distances on the
        # placement taxa of its gene, on its sample of N_g quartets, so the
        # positions in the plane come from those distances and not from the
        # stored distances of the chart search, each on the taxa that its
        # anchor pair shares.
        anchors = (survey.framework.anchors_on_placement_taxa(rec.chart, rec.gene,
                                                              n=rec.quartet_n)
                   if isinstance(survey.metric, QuartetMetric) else None)
        x, y, _logL, z = arch.points(coords="cartesian", anchors=anchors)
        lam1, lam2, _logL, _z = arch.points(coords="barycentric")
        X = np.column_stack([x, y])
        target = targets.get(rec.gene)

        if matched_only:
            # Only the distances of the subset are computed.
            if target is not None and target < n:
                subset = even_subset(n, target)
                Ds, _size = exact_distances([trees[i] for i in subset], metric)
                rows["matched"].append(matched_row(head, subset, Ds, X[subset]))
            print(f"  {time.time() - started:.0f} s", flush=True)
            continue

        D, sample_size = exact_distances(trees, metric)
        rows["records"].append(dict(
            **head, anchors="+".join(survey.charts[rec.chart].anchors),
            cell=arch.cell, quartet_n=int(rec.quartet_n),
            distance_metric=type(metric).__name__,
            distance_sample=sample_size))
        Y = mds(D, max(DIMENSIONS))
        plane_scores = map_scores(D, Y[:, :2], k)

        if cross:
            # The chart was made with the other metric, so only the measures
            # of the elites' own distances are written.
            rows["fidelity"].append({
                **head,
                **{f"plane_{key}": v for key, v in plane_scores.items()},
                "distance_median": float(np.median(D[np.triu_indices(n, 1)])),
                "intrinsic_dimension": intrinsic_dimension(D)})
            dims = {}
            first = None
            for d in DIMENSIONS:
                fd = faithfulness(D, Y[:, :d], k=k)
                dims[f"dim_{d}"] = fd.trustworthiness * fd.continuity
                if (first is None and fd.trustworthiness > FIDELITY_PASS
                        and fd.continuity > FIDELITY_PASS):
                    first = d
            rows["dimensions"].append(dict(**head, **dims, first_passing=first))
            s_exact, k_exact, _lab = best_clustering(D)
            rows["clusters"].append(dict(**head, silhouette_exact=s_exact,
                                         clusters_exact=k_exact))
            print(f"  {time.time() - started:.0f} s", flush=True)
            continue

        if isinstance(metric, QuartetMetric):
            # The pair distances of the quartet record measure are those of D,
            # bit for bit: one kernel, on the same sample (cloud_sample).  D
            # is already computed, so the measure reads every pair up to
            # FIDELITY_EXACT_MAX elites, as for the branch score, and not up
            # to the smaller limit of measure_record for the quartet metric.
            assert len(cloud_sample(trees, metric)) == sample_size
            f = distance_fidelity(lambda p: D[p[:, 0], p[:, 1]], X, z,
                                  places=np.column_stack([lam1, lam2]),
                                  cell=arch.cell, seed=int(rec.seed),
                                  result_digest=rec.result_digest)
        else:
            f = measure_record(rec, metric)

        chart_scores = map_scores(D, X, k)
        rows["fidelity"].append({
            **head,
            "record_trustworthiness": f.trustworthiness,
            "record_trustworthiness_se": f.trustworthiness_se,
            "record_continuity": f.continuity,
            "record_continuity_se": f.continuity_se,
            "record_rows": f.rows,
            "record_squared_distance_kept": f.squared_distance_kept,
            "z_median": f.z_median, "z_p90": f.z_p90,
            "cell_pairs": f.cell_pairs, "cell_median": f.cell_median,
            "cell_ratio": f.cell_ratio, "distance_median": f.distance_median,
            **{f"chart_{key}": v for key, v in chart_scores.items()},
            **{f"plane_{key}": v for key, v in plane_scores.items()},
            "intrinsic_dimension": intrinsic_dimension(D)})

        dims = {"chart_t_times_c": chart_scores["t_times_c"]}
        first = None
        for d in DIMENSIONS:
            fd = faithfulness(D, Y[:, :d], k=k)
            dims[f"dim_{d}"] = fd.trustworthiness * fd.continuity
            if (first is None and fd.trustworthiness > FIDELITY_PASS
                    and fd.continuity > FIDELITY_PASS):
                first = d
        rows["dimensions"].append(dict(**head, **dims, first_passing=first))

        s_exact, k_exact, lab_exact = best_clustering(D)
        s_chart, k_chart, lab_chart = best_clustering(squareform(pdist(X)))
        rows["clusters"].append(dict(
            **head, silhouette_exact=s_exact, clusters_exact=k_exact,
            silhouette_chart=s_chart, clusters_chart=k_chart,
            inflation=s_chart - s_exact,
            agreement=(adjusted_mutual_info_score(lab_exact, lab_chart)
                       if lab_exact is not None and lab_chart is not None
                       else None)))

        if target is not None and target < n:
            subset = even_subset(n, target)
            rows["matched"].append(matched_row(head, subset,
                                               D[np.ix_(subset, subset)], X[subset]))
        print(f"  {time.time() - started:.0f} s", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    for name, table in rows.items():
        if not table:
            continue
        frame = pl.DataFrame(table, infer_schema_length=None)
        frame.write_csv(out / f"{name}.csv")
        with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3,
                       tbl_width_chars=400):
            print(f"\n{name}\n{frame}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("survey", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--match", type=Path,
                    help="a survey file whose elite count of each gene sets the "
                         "size of the subsets of matched.csv")
    ap.add_argument("--metric-from", type=Path,
                    help="a survey file whose metric gives the distances, in "
                         "place of the survey's own; only the measures of the "
                         "elites' own distances are written")
    ap.add_argument("--matched-only", action="store_true",
                    help="write only matched.csv, from the distances of each "
                         "subset")
    args = ap.parse_args()
    measure(args.survey, args.out, args.match, args.metric_from, args.matched_only)


if __name__ == "__main__":
    main()
