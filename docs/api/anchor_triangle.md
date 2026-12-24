# Anchor Triangle and Chart

The chart is fixed by three anchor trees. This module builds the anchor triangle
from pairwise clade-branch-score distances, validates its conditioning, and
places a query tree in barycentric coordinates. See
[A chart of tree space fixed by three anchor trees](../theory/index.md#4-a-chart-of-tree-space-fixed-by-three-anchor-trees).

::: hifuku.anchor_triangle.AnchorTriangle

::: hifuku.anchor_triangle.TreeMetric

::: hifuku.anchor_triangle.BranchScoreMetric

::: hifuku.anchor_triangle.compute_anchor_distances

::: hifuku.anchor_triangle.embed_anchor_triangle

::: hifuku.anchor_triangle.triangle_quality

::: hifuku.anchor_triangle.barycentric

::: hifuku.anchor_triangle.gdop

## Quartet placement

For a chart with the quartet metric, each gene is placed with the anchor
distances measured again on its placement taxa, the taxa that it shares
with the three anchors, on its own quartet sample. The chart keeps its one
anchor triangle; only the taxa of the three distances change. The sample
size `N_g` of each gene is the smallest size at which the position error,
estimated from the gene's own tree, is no larger than the cell side, with
`QUARTET_N` as a cap. See the
[quartet metric](../theory/quartet-metric.md#3-the-sample-and-the-sample-size-of-each-gene).

::: hifuku.anchor_triangle.anchors_on_placement_taxa

::: hifuku.anchor_triangle.quartet_sample_size

::: hifuku.anchor_triangle.quartet_sample_bounds

::: hifuku.anchor_triangle.QuartetSampleBounds

::: hifuku.anchor_triangle.quartet_position_spread

::: hifuku.anchor_triangle.quartet_second_order_spread

::: hifuku.anchor_triangle.quartet_position_error

::: hifuku.anchor_triangle.quartet_sample_for_cell

::: hifuku.anchor_triangle.quartet_sample_floor

::: hifuku.anchor_triangle.QuartetCellWarning
