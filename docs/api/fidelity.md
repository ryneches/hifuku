# Chart Fidelity

The chart is the behavior descriptor of a survey, so how well it keeps the tree
distances between elites decides which trees an archive treats as the same.
This module measures that for one archive, against the exact tree distances:
the trustworthiness and continuity of the chart positions, the fraction of
squared tree distance that the chart keeps, the median and the 90th
percentile of the out-of-plane residual, and the tree distance between elites
within one cell side of each other on the chart. The last is about the
archive and not the picture: it gives the span of one cell side, about one
topology move, as a tree distance (Section 5.1 of the theory overview).

`hifuku run` and `hifuku survey` measure every archive after the survey,
print the result, and store it in the survey file, unless `--no-fidelity` is
given. `hifuku inspect` prints what a file holds. `Survey.measure_fidelity`
measures a survey from Python, and `Survey.fidelity_of` reads one record's
measurement.

The full matrix of tree distances is never formed. The fraction kept is a ratio
of spreads about two centroids, and costs time linear in the elite count.
Trustworthiness and continuity cost time quadratic in the elite count, in
blocks of rows. Above `FIDELITY_EXACT_MAX` elites they are estimated from a
sample of `FIDELITY_SAMPLE` elites, and the result records the sample size and
the standard error.

The quartet metric has no finite explicit coordinates. For a survey with the
quartet metric, `measure_record` compares all the elites of a record on one
quartet sample and calls `distance_fidelity`, which gives the same measures
from the distances of pairs of elites. Each quartet distance is a sum over
the quartet sample, so for this metric the exact limit is
`QUARTET_FIDELITY_EXACT_MAX` (800 elites), a declared cost limit. Up to the
limit the function reads every pair. Above it, it reads the distances from
each sampled elite to every elite, and estimates the squared distance over
all pairs from those rows. The exact and the sampled counts of distances are
equal at 801 elites, one above the limit, so the cost rises with the elite
count without a step;
`distance_pairs` gives the count. The record measures of the module need only
distances, so none of them is missing for the quartet metric. The
out-of-plane residual is the residual that the survey stored for each elite.
The minimum spanning tree of the notebook view (`SurveyView(..., mst=True)`)
still reads split coordinates, and so it is for the branch score only.

Ref: venna2001neighborhood, gower1966pcoa, smith2022robust, endres2003metric.
The identities are verified in
`docs/theory/algebra/venna2001neighborhood-gower1966pcoa-chart-fidelity.py`.

The module also finds the minimum spanning tree of the elites by their exact
tree distances, and the chart's extension factor of that tree (Smith 2022):
the tree's length on the chart, over the length of the chart's own minimum
spanning tree. The factor is 1 when the chart keeps the tree. It grows as the
chart puts elites that are near in tree space far apart. Drawn on the chart,
the tree shows where this occurs: long edges cross the chart there. The
notebook view draws the tree with `SurveyView(..., mst=True)`, and the browser
application draws it at each checkpoint and shows the factor in its
diagnostics.

::: hifuku.fidelity.chart_fidelity

::: hifuku.fidelity.distance_fidelity

::: hifuku.fidelity.distance_pairs

::: hifuku.fidelity.sampled_rows

::: hifuku.fidelity.measure_record

::: hifuku.fidelity.ChartFidelity

::: hifuku.fidelity.minimum_spanning_tree

::: hifuku.fidelity.mst_extension
