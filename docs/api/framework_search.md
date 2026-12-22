# Searching for the Anchors

`ChartTable.select` reads every triple a pool of anchors admits. The count of
those triples grows as the cube of the pool, and the selection reads them in a
loop that grows faster still, so the step costs about the fifth power of the
anchor count. A gene set of a few hundred genes cannot all be anchors.

The anchors do not have to be the gene set. A framework is a coordinate system,
and a gene is charted on it whether or not that gene is one of its anchors. So
a search draws a pool of `k` anchors out of the `n` genes, scores the framework
it gives, and keeps the best pool. Every gene is charted on the winner, anchors
included.

## What the score measures

`framework_score` takes each gene's misfit on the chart that suits it best, and
reports the 90th percentile over the genes. The percentile, rather than the
mean, is what makes two pools comparable: a pool that charts most genes well
and a few badly is worse than one that charts them all moderately well, and the
mean hides that. The 10% of genes above the percentile are the ones a reader
should look at by hand.

A pool is discarded when it admits no usable chart, or when a gene fits none of
the charts chosen from it. A discarded pool is not a bad pool; it is a pool the
rest of the pipeline cannot use.

## How many pools to draw

The pools number C(n, k), which no search enumerates at these sizes. Drawing
`m` of them at random and keeping the best gives a pool in the best `q`
fraction of all pools with probability `1 - (1 - q)^m`. Inverting that,
`log(1 - c) / log(1 - q)` draws earn confidence `c`. Fifty-nine draws put the
best of them in the best 5% of pools with 95% probability, whatever `n` and `k`
are: the bound does not depend on the size of the space being sampled.

This is a claim about **rank**, not about quality. It says where the chosen
pool stands among the pools, and it says nothing about how much better the best
pool would be. A gene set whose pools are all much the same is served well by
any of them, and one with a single outstanding pool is not served well by a
pool in the best 5%. The search reports the score so that the question can be
asked of the number rather than of the confidence.

A search that is given fewer draws than the confidence asks for reports the
confidence those draws earn, not the one requested. A search whose draws reach
C(n, k) scores every pool, and then there is nothing left to be uncertain
about.

Ref: bergstra2012random, verified in
`docs/theory/algebra/bergstra2012random-sample-confidence.py`.

## A pool that spreads over the gene set

Alongside the draws, the search scores one pool chosen to spread: farthest-point
selection on the anchor distance graph, which takes the gene farthest from
everything already chosen. It is the pool a person would pick by hand, and it is
scored so the draws have something to beat. `SearchResult.heuristic_won` says
whether it tied or won, which is a finding about the gene set: it means the
spread pool was as good as a sample of 59 could find.

## From the command line

```
hifuku charts *.faa --out framework.toml --anchors 25
```

Searching 351 alignments for a pool of 25 anchors scores 59 drawn pools and one
chosen to spread, and takes 5.3 min on one 20-core Cortex-X925. The pools are
scored one after another; what makes that practical is that each pool's
selection scores its candidates in one set of array operations, which
`api/charts.md` describes.

The framework file then carries a `[search]` table recording the seed, the
draws, the claim, and the score. The charts themselves are written as always,
so a framework from a search is read by everything that reads a framework.

::: hifuku.framework_search.search_frameworks

::: hifuku.framework_search.SearchResult

::: hifuku.framework_search.draws_for_confidence

::: hifuku.charts.framework_score

::: hifuku.charts.farthest_point_pool

::: hifuku.charts.pool_table
