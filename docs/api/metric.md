# Tree Metric

The normalized branch-score metric. Two trees are cut to the `m` taxa they
share, and the squared distance is

`d^2 = (1-w) * (1 - B / sqrt(A C)) + w * RF / (2m - 6)`,

where `A` and `C` are the squared lengths of the two split-length vectors, `B`
is their inner product, and `RF` is the Robinson-Foulds count. Both terms lie
in [0, 1], so `w` weights topology against branch length in the same way on
every data set, and no two trees are further apart than 1. The chart owns a
metric instance built with its topology weight.

::: hifuku.metric.BranchScoreMetric

::: hifuku.metric.TreeMetric

## Quartet metric

The quartet Jensen-Shannon metric is the second implementation of
`TreeMetric`. For a fixed sample of quartets, each tree gives each quartet a
distribution over its three resolved types, from the scaled length of its
central edge. The squared distance is the mean Jensen-Shannon divergence of
the two distributions, in bits, with an optional rate term. A framework
selects it with `metric = "quartet"`, and `hifuku run` and `hifuku charts`
with `--metric quartet`. It is the default of the command line and of a new
`FrameworkSpec`. The branch score is `--metric branch_score`, and a framework
file that names no metric is a branch-score framework. The
[theory page](../theory/quartet-metric.md) gives the definition, the scale,
the quality, the sample and the precision.

::: hifuku.metric.QuartetMetric

::: hifuku.metric.QuartetSample

::: hifuku.metric.quartet.scale_constant

::: hifuku.metric.quartet.placement_taxa

::: hifuku.metric.quartet.placement_sample

::: hifuku.metric.quartet.quartet_columns

::: hifuku.metric.quartet.scaled_lengths

::: hifuku.metric.quartet.tree_distributions

::: hifuku.metric.quartet.unrelated_baseline

::: hifuku.metric.quartet.quality_floor

::: hifuku.metric.quartet.QuartetTerms

::: hifuku.metric.quartet.QuartetAssessment

::: hifuku.metric.quartet.AnchorTable
