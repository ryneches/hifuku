# Chart fidelity

**Files:** [`studies/chart-fidelity/`](https://github.com/ryneches/hifuku/tree/main/studies/chart-fidelity)
on GitHub.

How faithfully the chart of a survey shows the trees of its archives. The
chart is the behavior descriptor of the survey, so its distortion changes
which trees the archive keeps, as well as how a reader interprets the map.
The measurements are those of Smith (2022) for a mapping of tree space,
applied to the chart, and three that are specific to Hifuku: the tree distance
across one niche, the two terms of the metric, and the share of each tree's
length that its terminal branches hold. The study supports Section 7.3 of the
theory overview and the review in `REVIEW_TREESPACE.md`.

## Steps

`build.py` runs two steps. Each writes a new folder,
`results_<step>/<UTC time>/`, with the settings, the commit of the checkout
and the log.

1. **survey**: one survey of the ten *Nucleocytoviricota* core alignments
   (study [`ncldv-markers`](../ncldv-markers/README.md), run
   `results_core/20261211T084338Z`), with the charts that `hifuku run`
   chooses, the LG model and 600,000 variations per gene. The run holds the
   survey file, `chart_fidelity.h5`, and the charts, `plan.toml`.
2. **measure**: `measure.py` on the survey file of a named survey run. The
   run holds one CSV table for each measurement:
   - `fidelity.csv`: trustworthiness, continuity, the squared correlation of
     the distances, the fraction of squared distance kept and the minimum
     spanning tree extension factor, for the chart and for the best plane
     (two-dimensional classical scaling of the exact distances). Also the
     out-of-plane residual, the median tree distance and the intrinsic
     dimension.
   - `niches.csv`: the tree distance between elites within a separation on
     the chart, against all pairs, for separations of one cell side and of a
     half, a quarter and an eighth of it.
   - `clusters.csv`: the silhouette coefficient from the exact distances and
     from the chart, and the agreement of the two clusterings.
   - `metric_terms.csv` and `anchor_terms.csv`: the length term and the
     topology term of the metric, over elite pairs, elite-to-anchor pairs
     and anchor pairs.
   - `dimensions.csv`: the fidelity of classical scaling in one to eight
     dimensions.
   - `terminal_share.csv`: the share of each tree's squared split-length
     vector that its terminal splits hold.

```
python studies/chart-fidelity/build.py survey --device cuda
python studies/chart-fidelity/build.py measure --survey <time>
```

The survey takes about six minutes on CUDA on an NVIDIA GB10. The measure
step computes the exact distance matrix of each archive, and takes about
half a minute on that machine for an archive of 60,000 variations per gene.

The results are not shipped. They describe one survey, and the survey step
makes them again.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Smith, M. R. (2022). Robust analysis of phylogenetic tree space. *Systematic Biology*, **71**(5), 1255-1270. The measures of a mapping: trustworthiness and continuity, the minimum spanning tree extension factor, silhouette inflation and the dimension count.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syab100)
- [:material-note-text-outline: Smith 2022](https://ryneches.github.io/hifuku/theory/literature/smith2022robust/)
- The bound on the length term from the terminal share is derived in [`docs/theory/algebra/smith2022robust-kuhner1994-chart-review.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/smith2022robust-kuhner1994-chart-review.py), result 1.
- [:material-code-tags: `hifuku.ordination`](https://ryneches.github.io/hifuku/api/ordination/#hifuku.ordination)
</div>
