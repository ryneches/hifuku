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

## Scoring a round at once

`select` scores every candidate it might add, each round, and takes the best.
Almost all of a score goes on reaching a configuration to start from, rather
than on the majorization the score exists to run. Measured at 25 anchors, as
shares of one solve: the starting configuration 84%, of it the shortest paths
46% and the classical scaling 36%; the pseudo-inverse 8%; the majorization 8%.

Each candidate reads its own pairs, so none of that arithmetic is shared
between candidates. What batching saves is the cost of reaching for it one
candidate at a time. `reconstruction_errors` scores a round through
`smacof_many`: a Floyd-Warshall relaxation over the stack for the shortest
paths, and one stacked eigendecomposition for the classical scaling. Both are
exact, so the distances are the ones the one-at-a-time routines give, and the
selections are identical. Each weighting still stops on its own improvement,
and one that has stopped is dropped from the arrays the later steps touch: the
median candidate settles in four steps while the slowest runs to the cap.

A round of a large pool holds thousands of candidates, and the stacked solve
keeps about a dozen arrays of `(C, n, n)`, so a round is scored in chunks of
`SMACOF_BATCH`. Without that, the memory a round needs would grow as the fifth
power of the anchor count, and a pool large enough to be slow would be a pool
too large to fit.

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

::: hifuku.charts.smacof_many
