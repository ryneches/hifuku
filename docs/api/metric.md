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
