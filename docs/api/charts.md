# Chart Selection

A chart is three anchor trees embedded in a plane, and a survey runs genes on
it. A gene charted on a poor triangle is measured through a badly conditioned
coordinate frame, so the choice of charts matters.

Measurement is separated from policy. `chart_table` measures the whole candidate
space once: the pairwise anchor graph, the quality of every triple, and how flat
each gene sits on each triple. `ChartTable.select` is one policy over that
table, and a caller who wants another may filter `Q`, read a `fit` row, or hand
a chosen set straight to `assign_genes`.

Measurement needs no survey. Locating a gene's own tree on a candidate chart and
reading its out-of-plane residual says how flat that chart is for that gene, and
that is a distance calculation.

`reconstruction_error` scores a candidate set by re-embedding the pairs its
triangles cover and measuring the result against *every* pair, including the
ones no chart covers. Scoring only the covered pairs would reward a thin set for
having fewer terms.

The selection thresholds default to the values `AnchorTriangle.from_anchors`
enforces, so a chart this policy chooses is one the survey will accept.

## In the browser

The browser application chooses charts with the same rules
(`docs/app/charts.js`): the same usable triples, the same greedy order, ties
broken by the lower row, and the same tolerances. The anchor distances,
`B_frac` and `Q` are the same bit for bit. The reconstruction error is not
computed operation for operation as Python computes it: Python's SMACOF takes
a pseudo-inverse from LAPACK, a start from numpy's eigensolver and SciPy's
shortest paths, and the browser uses a closed-form pseudo-inverse of the
weighted Laplacian, the shared Jacobi eigensolver and Floyd-Warshall. The two
errors agree to rounding, so the two selections differ only where two
candidate charts score within rounding of each other. On the studies of the
repository the closest decision was 1.75e-5 apart, and no perturbation of the
distances up to 1e-4 changed a selection. The consequence, in an extremely
rare case, is one reasonable chart in place of another reasonable chart:
either passes every check a survey applies.

Ref: deleeuw2009smacof, verified in
`docs/theory/algebra/deleeuw2009smacof-majorization.py`.

::: hifuku.charts.chart_table

::: hifuku.charts.ChartTable

::: hifuku.charts.assign_genes

::: hifuku.charts.smacof
