# Ordination

A survey illuminates one chart at a time. Synthesis puts the elite trees of
every chart in one picture, which needs distances between trees that no single
chart holds.

The tree metric is squared Euclidean by construction, so a tree can be written
as a point whose ordinary distance to another point *is* the tree distance.
`split_coordinates` is that construction, and it makes `distances` exact rather
than an approximation. The whole cloud is therefore handled without subsampling:
the coordinate width follows the number of distinct splits, which the taxon set
bounds, not the number of trees.

`faithfulness` carries the scientific claim. A cloud of elite trees occupies
more than two dimensions, so no plane keeps both its distances and its
neighborhoods, and the measures state which was kept. `neighbor_rank` answers
where a map is untrustworthy rather than only how much.

This module returns arrays and dataclasses. It imports no plotting library, and
`ordinate` is a convenience whose t-SNE import is lazy. A caller may embed with
any tool and hand the result to `faithfulness`, which scores every method on the
same terms.

Ref: gower1966pcoa, venna2001neighborhood, facco2017twonn. Each construction is
verified in `docs/theory/algebra/`.

::: hifuku.ordination.split_coordinates

::: hifuku.ordination.distances

::: hifuku.ordination.mds

::: hifuku.ordination.ScalingReport

::: hifuku.ordination.faithfulness

::: hifuku.ordination.Faithfulness

::: hifuku.ordination.intrinsic_dimension

::: hifuku.ordination.project_landmarks

::: hifuku.ordination.ordinate
